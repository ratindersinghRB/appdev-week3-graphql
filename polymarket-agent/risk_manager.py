"""
Risk management layer.

Responsibilities:
  - Kelly criterion position sizing (fractional Kelly for safety)
  - Hard caps: max position size, max concurrent positions
  - Daily loss limit enforcement
  - Orderbook liquidity validation
"""

from __future__ import annotations

import logging

import config
from polymarket_client import Orderbook
from portfolio import Portfolio

logger = logging.getLogger(__name__)


class RiskManager:
    """
    Validates and sizes every trade before it reaches the exchange.

    All public methods are pure functions (no side effects) except for
    logging, so they are straightforward to unit-test.
    """

    # ------------------------------------------------------------------
    # Position sizing
    # ------------------------------------------------------------------

    @staticmethod
    def kelly_size(
        prob: float,
        price: float,
        bankroll: float,
    ) -> float:
        """
        Fractional Kelly criterion position size in USD.

        For a binary bet:
            b  = net odds = (1 - price) / price  (payout per dollar risked)
            p  = estimated probability of winning
            q  = 1 - p
            f* = (b * p - q) / b  × KELLY_FRACTION × bankroll

        Returns 0 if the edge is negative (expected-value negative trade).

        Args:
            prob:     Claude's estimated probability that the outcome is YES.
            price:    Current market ask price for that outcome (0–1).
            bankroll: Total available capital in USD.
        """
        if price <= 0 or price >= 1:
            return 0.0
        b = (1.0 - price) / price      # net odds
        q = 1.0 - prob
        f_star = (b * prob - q) / b    # full Kelly fraction

        if f_star <= 0:
            return 0.0                  # negative edge — skip

        raw_size = f_star * config.KELLY_FRACTION * bankroll
        return max(raw_size, 0.0)

    # ------------------------------------------------------------------
    # Trade validation
    # ------------------------------------------------------------------

    def validate_trade(
        self,
        market_id: str,
        requested_size_usd: float,
        portfolio: Portfolio,
        bankroll: float,
    ) -> tuple[bool, float]:
        """
        Validate and potentially reduce a proposed trade size.

        Returns:
            (approved: bool, adjusted_size_usd: float)

        A trade is rejected outright when:
          - The daily loss limit has already been breached.
          - MAX_CONCURRENT_POSITIONS is already full.
          - The minimum order size cannot be met.

        A trade is size-capped when it exceeds MAX_POSITION_PCT × bankroll.
        """
        # 1. Daily loss limit
        if portfolio.is_daily_loss_limit_breached(bankroll):
            logger.warning("Daily loss limit breached — rejecting trade for %s", market_id)
            return False, 0.0

        # 2. Concurrent position cap
        if (
            market_id not in portfolio.open_positions
            and portfolio.position_count >= config.MAX_CONCURRENT_POSITIONS
        ):
            logger.warning(
                "Max concurrent positions (%d) reached — rejecting %s",
                config.MAX_CONCURRENT_POSITIONS,
                market_id,
            )
            return False, 0.0

        # 3. Cap at MAX_POSITION_PCT of bankroll
        max_size = config.MAX_POSITION_PCT * bankroll
        size = min(requested_size_usd, max_size)

        if size < config.MIN_ORDER_SIZE_USD:
            logger.info(
                "Calculated size $%.2f below minimum $%.2f — skipping %s",
                size, config.MIN_ORDER_SIZE_USD, market_id,
            )
            return False, 0.0

        if size < requested_size_usd:
            logger.info(
                "Size capped from $%.2f → $%.2f for %s",
                requested_size_usd, size, market_id,
            )

        return True, round(size, 2)

    # ------------------------------------------------------------------
    # Liquidity check
    # ------------------------------------------------------------------

    @staticmethod
    def check_liquidity(orderbook: Orderbook, side: str = "YES") -> bool:
        """
        Return True if there is enough depth in the orderbook to trade.

        We require at least MIN_LIQUIDITY_USD total (bids + asks) on the
        chosen side.
        """
        liquidity = (
            orderbook.yes_liquidity_usd
            if side == "YES"
            else orderbook.no_liquidity_usd
        )
        if liquidity < config.MIN_LIQUIDITY_USD:
            logger.debug(
                "Insufficient liquidity on %s side: $%.0f < $%.0f",
                side, liquidity, config.MIN_LIQUIDITY_USD,
            )
            return False
        return True

    # ------------------------------------------------------------------
    # Spread filter
    # ------------------------------------------------------------------

    @staticmethod
    def spread_is_acceptable(orderbook: Orderbook) -> bool:
        """Return True if the YES bid-ask spread is within MAX_SPREAD_PCT."""
        ok = orderbook.spread_pct <= config.MAX_SPREAD_PCT
        if not ok:
            logger.debug(
                "Spread too wide for %s: %.1f%% > %.1f%%",
                orderbook.market_id,
                orderbook.spread_pct * 100,
                config.MAX_SPREAD_PCT * 100,
            )
        return ok
