"""
Portfolio state management.

Tracks open positions, realised/unrealised P&L, and persists every trade
to a newline-delimited JSON log for audit purposes.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Optional

import config

logger = logging.getLogger(__name__)


@dataclass
class OpenPosition:
    market_id: str
    token_id: str
    side: str           # "YES" or "NO"
    size_shares: float
    entry_price: float
    current_price: float
    opened_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    @property
    def cost_basis_usd(self) -> float:
        return self.size_shares * self.entry_price

    @property
    def current_value_usd(self) -> float:
        return self.size_shares * self.current_price

    @property
    def unrealised_pnl_usd(self) -> float:
        return self.current_value_usd - self.cost_basis_usd

    @property
    def pnl_pct(self) -> float:
        if self.entry_price == 0:
            return 0.0
        return (self.current_price - self.entry_price) / self.entry_price


class Portfolio:
    """
    In-memory portfolio tracker with JSONL-based trade persistence.

    Positions are keyed by market_id.  If a position for the same market
    already exists, a new entry is opened alongside it (simple append model).
    """

    def __init__(self, starting_balance_usdc: float = 0.0) -> None:
        self._positions: dict[str, OpenPosition] = {}
        self._starting_balance = starting_balance_usdc
        self._realised_today: float = 0.0
        self._today = date.today()
        os.makedirs(config.LOG_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # Position management
    # ------------------------------------------------------------------

    def open_position(
        self,
        market_id: str,
        token_id: str,
        side: str,
        size_shares: float,
        entry_price: float,
    ) -> None:
        pos = OpenPosition(
            market_id=market_id,
            token_id=token_id,
            side=side,
            size_shares=size_shares,
            entry_price=entry_price,
            current_price=entry_price,
        )
        self._positions[market_id] = pos
        logger.info(
            "Opened %s position: market=%s size=%.4f entry=%.3f",
            side, market_id, size_shares, entry_price,
        )

    def close_position(self, market_id: str, exit_price: float) -> Optional[float]:
        """Close position and return realised P&L in USD, or None if not found."""
        pos = self._positions.pop(market_id, None)
        if pos is None:
            return None
        pnl = (exit_price - pos.entry_price) * pos.size_shares
        self._record_daily_pnl(pnl)
        self._log_trade({
            "event": "close",
            "market_id": market_id,
            "side": pos.side,
            "size_shares": pos.size_shares,
            "entry_price": pos.entry_price,
            "exit_price": exit_price,
            "realised_pnl_usd": round(pnl, 4),
            "timestamp": datetime.utcnow().isoformat(),
        })
        logger.info(
            "Closed position: market=%s pnl=%.4f USD (%.1f%%)",
            market_id, pnl, pos.pnl_pct * 100,
        )
        return pnl

    def update_price(self, market_id: str, current_price: float) -> None:
        if market_id in self._positions:
            self._positions[market_id].current_price = current_price

    def update_prices(self, prices: dict[str, float]) -> None:
        for market_id, price in prices.items():
            self.update_price(market_id, price)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    @property
    def open_positions(self) -> dict[str, OpenPosition]:
        return dict(self._positions)

    @property
    def position_count(self) -> int:
        return len(self._positions)

    def get_unrealised_pnl(self) -> float:
        return sum(p.unrealised_pnl_usd for p in self._positions.values())

    def get_daily_pnl(self) -> float:
        """Realised today + current unrealised."""
        self._maybe_reset_daily()
        return self._realised_today + self.get_unrealised_pnl()

    def get_total_exposure_usd(self) -> float:
        return sum(p.cost_basis_usd for p in self._positions.values())

    def check_stop_losses(self) -> list[str]:
        """Return market IDs where position loss exceeds STOP_LOSS_PCT."""
        hits = []
        for market_id, pos in self._positions.items():
            if pos.pnl_pct <= -config.STOP_LOSS_PCT:
                logger.warning(
                    "Stop-loss triggered: market=%s pnl=%.1f%%",
                    market_id, pos.pnl_pct * 100,
                )
                hits.append(market_id)
        return hits

    def is_daily_loss_limit_breached(self, bankroll: float) -> bool:
        """True if today's P&L is worse than -DAILY_LOSS_LIMIT_PCT × bankroll."""
        if bankroll <= 0:
            return False
        return self.get_daily_pnl() < -(config.DAILY_LOSS_LIMIT_PCT * bankroll)

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def record_decision(self, decision_data: dict) -> None:
        """Append a Claude trade decision to the decisions log."""
        self._append_jsonl(config.DECISIONS_LOG, decision_data)

    def _log_trade(self, trade_data: dict) -> None:
        self._append_jsonl(config.TRADES_LOG, trade_data)

    @staticmethod
    def _append_jsonl(path: str, data: dict) -> None:
        try:
            with open(path, "a") as f:
                f.write(json.dumps(data) + "\n")
        except OSError as exc:
            logger.error("Failed to write log %s: %s", path, exc)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _record_daily_pnl(self, amount: float) -> None:
        self._maybe_reset_daily()
        self._realised_today += amount

    def _maybe_reset_daily(self) -> None:
        today = date.today()
        if today != self._today:
            self._today = today
            self._realised_today = 0.0
