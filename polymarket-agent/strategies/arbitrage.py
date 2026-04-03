"""
Arbitrage strategy.

On Polymarket every market resolves to exactly $1.00.
Therefore: YES_price + NO_price should always equal ~$1.00.

When the sum falls below ARBITRAGE_MAX_SUM (default 0.97), buying both YES
and NO locks in a risk-free profit of (1.00 - sum) dollars per share pair.

This strategy requires NO Claude inference — it is purely mechanical.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import config
from polymarket_client import Market, Orderbook, PolymarketClient

logger = logging.getLogger(__name__)


@dataclass
class ArbitrageOpportunity:
    market: Market
    orderbook: Orderbook
    yes_ask: float          # price to buy YES
    no_ask: float           # price to buy NO
    sum_price: float        # yes_ask + no_ask
    profit_pct: float       # (1.0 - sum_price) expressed as a fraction


class ArbitrageStrategy:
    """
    Scan for YES + NO mispricing that yields guaranteed profit.

    Usage:
        strategy = ArbitrageStrategy()
        opps = strategy.scan(markets, client)
        for opp in opps:
            # buy YES and NO in equal notional amounts
    """

    def scan(
        self,
        markets: list[Market],
        client: PolymarketClient,
    ) -> list[ArbitrageOpportunity]:
        """
        Return all markets where buying both YES and NO is profitable.

        The ask prices (not mid prices) are used because those are the
        prices we actually pay when buying.
        """
        opportunities: list[ArbitrageOpportunity] = []

        for market in markets:
            ob = client.get_orderbook(market)
            if ob is None:
                continue

            yes_ask = ob.yes_best_ask
            no_ask = ob.no_best_ask

            if yes_ask <= 0 or no_ask <= 0:
                continue

            total = yes_ask + no_ask

            if total < config.ARBITRAGE_MAX_SUM:
                profit_pct = 1.0 - total
                opp = ArbitrageOpportunity(
                    market=market,
                    orderbook=ob,
                    yes_ask=yes_ask,
                    no_ask=no_ask,
                    sum_price=total,
                    profit_pct=profit_pct,
                )
                opportunities.append(opp)
                logger.info(
                    "Arbitrage found: %s | YES=%.3f NO=%.3f sum=%.3f profit=%.1f%%",
                    market.question[:60],
                    yes_ask,
                    no_ask,
                    total,
                    profit_pct * 100,
                )

        opportunities.sort(key=lambda o: o.profit_pct, reverse=True)
        return opportunities
