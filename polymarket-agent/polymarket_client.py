"""
Thin wrapper around py-clob-client that exposes a clean typed interface.

Authentication is two-level:
  L1 — EIP-712 private-key signing to obtain API credentials (done once at startup).
  L2 — HMAC-SHA256 request signing using those credentials (handled transparently
        by ClobClient on every authenticated call).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes — keep the rest of the codebase independent of py-clob-client
# ---------------------------------------------------------------------------

@dataclass
class Market:
    market_id: str          # condition_id used by CLOB
    question: str
    yes_token_id: str
    no_token_id: str
    volume_usd: float
    active: bool
    closed: bool


@dataclass
class Orderbook:
    market_id: str
    yes_best_bid: float     # highest price someone will pay for YES
    yes_best_ask: float     # lowest price someone will sell YES
    no_best_bid: float
    no_best_ask: float
    yes_liquidity_usd: float
    no_liquidity_usd: float

    @property
    def yes_mid(self) -> float:
        return (self.yes_best_bid + self.yes_best_ask) / 2

    @property
    def no_mid(self) -> float:
        return (self.no_best_bid + self.no_best_ask) / 2

    @property
    def spread_pct(self) -> float:
        if self.yes_best_ask == 0:
            return 1.0
        return (self.yes_best_ask - self.yes_best_bid) / self.yes_best_ask


@dataclass
class Position:
    market_id: str
    token_id: str
    side: str               # "YES" or "NO"
    size: float             # number of shares
    entry_price: float
    current_price: float

    @property
    def pnl_pct(self) -> float:
        if self.entry_price == 0:
            return 0.0
        return (self.current_price - self.entry_price) / self.entry_price


@dataclass
class OrderResult:
    order_id: str
    success: bool
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class PolymarketClient:
    """
    Authenticated Polymarket CLOB client.

    Usage:
        client = PolymarketClient()
        markets = client.get_markets()
        ob = client.get_orderbook(markets[0])
    """

    def __init__(self) -> None:
        try:
            from py_clob_client.client import ClobClient
            from py_clob_client.clob_types import ApiCreds
        except ImportError as exc:
            raise ImportError(
                "py-clob-client is not installed. "
                "Run: pip install -r requirements.txt"
            ) from exc

        self._ClobClient = ClobClient
        self._ApiCreds = ApiCreds

        # L1 auth: sign with private key to derive API credentials
        logger.info("Initialising Polymarket CLOB client (L1 auth)…")
        self._client = ClobClient(
            host=config.CLOB_HOST,
            chain_id=config.CHAIN_ID,
            key=config.PRIVATE_KEY,
        )
        creds = self._client.create_or_derive_api_creds()
        self._client.set_api_creds(creds)
        logger.info("Polymarket client authenticated (L1 + L2 ready).")

    # ------------------------------------------------------------------
    # Market data
    # ------------------------------------------------------------------

    def get_markets(self, limit: int = config.MAX_MARKETS_PER_SCAN) -> list[Market]:
        """Return active, non-closed markets ordered by volume (descending)."""
        try:
            raw = self._client.get_markets()
        except Exception as exc:
            logger.error("get_markets failed: %s", exc)
            return []

        markets: list[Market] = []
        for m in raw:
            try:
                tokens = m.get("tokens", [])
                yes_token = next((t for t in tokens if t.get("outcome") == "Yes"), None)
                no_token = next((t for t in tokens if t.get("outcome") == "No"), None)
                if not yes_token or not no_token:
                    continue
                markets.append(Market(
                    market_id=m["condition_id"],
                    question=m.get("question", ""),
                    yes_token_id=yes_token["token_id"],
                    no_token_id=no_token["token_id"],
                    volume_usd=float(m.get("volume", 0) or 0),
                    active=bool(m.get("active", True)),
                    closed=bool(m.get("closed", False)),
                ))
            except (KeyError, TypeError, ValueError):
                continue

        # Only trade active, open markets
        markets = [m for m in markets if m.active and not m.closed]
        # Sort by volume descending so we look at the most liquid first
        markets.sort(key=lambda m: m.volume_usd, reverse=True)
        return markets[:limit]

    def get_orderbook(self, market: Market) -> Optional[Orderbook]:
        """Fetch best bid/ask for YES and NO tokens."""
        try:
            yes_book = self._client.get_order_book(market.yes_token_id)
            no_book = self._client.get_order_book(market.no_token_id)
        except Exception as exc:
            logger.warning("get_orderbook(%s) failed: %s", market.market_id, exc)
            return None

        def best_bid(book) -> float:
            bids = getattr(book, "bids", []) or []
            if not bids:
                return 0.0
            return max(float(b.price) for b in bids)

        def best_ask(book) -> float:
            asks = getattr(book, "asks", []) or []
            if not asks:
                return 1.0
            return min(float(a.price) for a in asks)

        def liquidity_usd(book) -> float:
            bids = getattr(book, "bids", []) or []
            asks = getattr(book, "asks", []) or []
            total = 0.0
            for entry in list(bids) + list(asks):
                try:
                    total += float(entry.price) * float(entry.size)
                except (TypeError, ValueError):
                    pass
            return total

        return Orderbook(
            market_id=market.market_id,
            yes_best_bid=best_bid(yes_book),
            yes_best_ask=best_ask(yes_book),
            no_best_bid=best_bid(no_book),
            no_best_ask=best_ask(no_book),
            yes_liquidity_usd=liquidity_usd(yes_book),
            no_liquidity_usd=liquidity_usd(no_book),
        )

    def get_balance_usdc(self) -> float:
        """Return available USDC balance."""
        try:
            bal = self._client.get_balance()
            return float(bal or 0)
        except Exception as exc:
            logger.error("get_balance failed: %s", exc)
            return 0.0

    def get_positions(self) -> list[Position]:
        """Return currently open positions."""
        try:
            raw = self._client.get_positions()
        except Exception as exc:
            logger.error("get_positions failed: %s", exc)
            return []

        positions = []
        for p in (raw or []):
            try:
                positions.append(Position(
                    market_id=p.get("market", ""),
                    token_id=p.get("asset_id", ""),
                    side=p.get("outcome", "YES"),
                    size=float(p.get("size", 0)),
                    entry_price=float(p.get("avg_price", 0)),
                    current_price=float(p.get("cur_price", 0)),
                ))
            except (TypeError, ValueError):
                continue
        return positions

    # ------------------------------------------------------------------
    # Order management
    # ------------------------------------------------------------------

    def place_order(
        self,
        token_id: str,
        side: str,            # "BUY" or "SELL"
        price: float,
        size_usdc: float,
        order_type: str = "GTC",
    ) -> OrderResult:
        """
        Place an order on the CLOB.

        size_usdc is the notional value in USDC.  The number of shares is
        derived as size_usdc / price.

        order_type: "GTC" (limit, rests), "FOK" (market, fill-or-kill).
        """
        if config.DRY_RUN:
            logger.info(
                "[DRY RUN] Would place %s %s order — token=%s price=%.3f size=$%.2f",
                order_type, side, token_id, price, size_usdc,
            )
            return OrderResult(order_id="dry-run", success=True)

        try:
            from py_clob_client.clob_types import OrderArgs, OrderType
            shares = round(size_usdc / price, 4)
            ot = OrderType.GTC if order_type == "GTC" else OrderType.FOK
            args = OrderArgs(
                token_id=token_id,
                price=round(price, 4),
                size=shares,
                side=side,
            )
            signed = self._client.create_order(args)
            resp = self._client.post_order(signed, ot)
            order_id = resp.get("orderID", "unknown") if resp else "unknown"
            logger.info("Order placed: %s", order_id)
            return OrderResult(order_id=order_id, success=True)
        except Exception as exc:
            logger.error("place_order failed: %s", exc)
            return OrderResult(order_id="", success=False, error=str(exc))

    def cancel_order(self, order_id: str) -> bool:
        if config.DRY_RUN:
            logger.info("[DRY RUN] Would cancel order %s", order_id)
            return True
        try:
            self._client.cancel(order_id)
            return True
        except Exception as exc:
            logger.error("cancel_order(%s) failed: %s", order_id, exc)
            return False

    def cancel_all_orders(self) -> bool:
        if config.DRY_RUN:
            logger.info("[DRY RUN] Would cancel all orders")
            return True
        try:
            self._client.cancel_all()
            return True
        except Exception as exc:
            logger.error("cancel_all_orders failed: %s", exc)
            return False
