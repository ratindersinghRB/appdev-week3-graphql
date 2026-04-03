"""
Value trading strategy.

Scans markets for candidates where the orderbook is liquid and the spread is
tight, then passes those candidates to the agent for Claude probability
estimation.  The agent decides buy YES / buy NO / skip based on estimated edge.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import config
from polymarket_client import Market, Orderbook, PolymarketClient
from risk_manager import RiskManager

logger = logging.getLogger(__name__)

risk = RiskManager()


@dataclass
class MarketCandidate:
    """A market that passed liquidity/spread pre-filters and is ready for Claude."""
    market: Market
    orderbook: Orderbook
    yes_price: float        # mid-price for YES
    no_price: float         # mid-price for NO


class ValueTradingStrategy:
    """
    Pre-filter markets to find liquid, tight-spread candidates for Claude analysis.

    Claude then estimates the true probability and compares it to market prices.
    Trades are placed when the edge exceeds VALUE_TRADE_MIN_EDGE.
    """

    def find_candidates(
        self,
        markets: list[Market],
        client: PolymarketClient,
    ) -> list[MarketCandidate]:
        """
        Return markets that pass all pre-filters.

        Pre-filters (in order):
          1. Volume > MIN_LIQUIDITY_USD (already sorted by caller, but we
             double-check to be safe)
          2. Orderbook exists
          3. Spread within MAX_SPREAD_PCT
          4. Sufficient liquidity on both sides
        """
        candidates: list[MarketCandidate] = []

        for market in markets:
            if market.volume_usd < config.MIN_LIQUIDITY_USD:
                continue

            ob = client.get_orderbook(market)
            if ob is None:
                continue

            if not risk.spread_is_acceptable(ob):
                continue

            if not risk.check_liquidity(ob, "YES"):
                continue

            if not risk.check_liquidity(ob, "NO"):
                continue

            candidates.append(MarketCandidate(
                market=market,
                orderbook=ob,
                yes_price=ob.yes_mid,
                no_price=ob.no_mid,
            ))
            logger.debug(
                "Candidate: %s | YES=%.3f NO=%.3f spread=%.1f%%",
                market.question[:60],
                ob.yes_mid,
                ob.no_mid,
                ob.spread_pct * 100,
            )

        logger.info("Value trading: %d candidates after pre-filter", len(candidates))
        return candidates
