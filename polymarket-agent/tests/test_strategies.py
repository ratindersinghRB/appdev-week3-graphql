"""Tests for strategy pre-filters — arbitrage scanner and value trading candidate filter."""

import pytest
from unittest.mock import MagicMock, patch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from polymarket_client import Market, Orderbook
from strategies.arbitrage import ArbitrageStrategy
from strategies.value_trading import ValueTradingStrategy


def make_market(market_id="mkt1", volume=50_000.0) -> Market:
    return Market(
        market_id=market_id,
        question="Will X happen by Y?",
        yes_token_id="yes_tok",
        no_token_id="no_tok",
        volume_usd=volume,
        active=True,
        closed=False,
    )


def make_orderbook(yes_bid=0.45, yes_ask=0.48, no_bid=0.50, no_ask=0.52, liquidity=5000.0) -> Orderbook:
    return Orderbook(
        market_id="mkt1",
        yes_best_bid=yes_bid,
        yes_best_ask=yes_ask,
        no_best_bid=no_bid,
        no_best_ask=no_ask,
        yes_liquidity_usd=liquidity,
        no_liquidity_usd=liquidity,
    )


class TestArbitrageStrategy:
    def test_detects_arbitrage_opportunity(self):
        strategy = ArbitrageStrategy()
        market = make_market()
        # YES ask = 0.46, NO ask = 0.48 → sum = 0.94 < 0.97
        ob = make_orderbook(yes_ask=0.46, no_ask=0.48)

        client = MagicMock()
        client.get_orderbook.return_value = ob

        opps = strategy.scan([market], client)
        assert len(opps) == 1
        assert opps[0].profit_pct == pytest.approx(1.0 - 0.94, abs=1e-6)

    def test_no_opportunity_when_sum_above_threshold(self):
        strategy = ArbitrageStrategy()
        market = make_market()
        # YES ask = 0.50, NO ask = 0.50 → sum = 1.00 ≥ 0.97
        ob = make_orderbook(yes_ask=0.50, no_ask=0.50)

        client = MagicMock()
        client.get_orderbook.return_value = ob

        opps = strategy.scan([market], client)
        assert len(opps) == 0

    def test_skips_market_with_no_orderbook(self):
        strategy = ArbitrageStrategy()
        market = make_market()
        client = MagicMock()
        client.get_orderbook.return_value = None

        opps = strategy.scan([market], client)
        assert len(opps) == 0

    def test_sorted_by_profit_descending(self):
        strategy = ArbitrageStrategy()
        m1 = make_market("mkt1")
        m2 = make_market("mkt2")
        ob1 = make_orderbook(yes_ask=0.46, no_ask=0.48)  # sum=0.94, profit=0.06
        ob2 = make_orderbook(yes_ask=0.44, no_ask=0.48)  # sum=0.92, profit=0.08

        client = MagicMock()
        client.get_orderbook.side_effect = [ob1, ob2]

        opps = strategy.scan([m1, m2], client)
        assert opps[0].profit_pct > opps[1].profit_pct


class TestValueTradingStrategy:
    def test_returns_candidate_for_liquid_tight_market(self):
        strategy = ValueTradingStrategy()
        market = make_market(volume=50_000.0)
        # Tight spread: (0.52 - 0.48) / 0.52 ≈ 7.7% — above MAX_SPREAD_PCT=5%
        # Use tighter spread
        ob = make_orderbook(yes_bid=0.49, yes_ask=0.51, no_bid=0.48, no_ask=0.50, liquidity=5000.0)

        client = MagicMock()
        client.get_orderbook.return_value = ob

        import config
        with patch.object(config, "MAX_SPREAD_PCT", 0.10):  # relax spread for test
            candidates = strategy.find_candidates([market], client)
        assert len(candidates) == 1

    def test_filters_out_low_volume_market(self):
        strategy = ValueTradingStrategy()
        market = make_market(volume=100.0)  # below MIN_LIQUIDITY_USD
        ob = make_orderbook()
        client = MagicMock()
        client.get_orderbook.return_value = ob

        candidates = strategy.find_candidates([market], client)
        assert len(candidates) == 0

    def test_filters_out_wide_spread(self):
        strategy = ValueTradingStrategy()
        market = make_market(volume=50_000.0)
        # Very wide spread: bid=0.10, ask=0.90
        ob = make_orderbook(yes_bid=0.10, yes_ask=0.90)
        client = MagicMock()
        client.get_orderbook.return_value = ob

        candidates = strategy.find_candidates([market], client)
        assert len(candidates) == 0

    def test_skips_market_with_no_orderbook(self):
        strategy = ValueTradingStrategy()
        market = make_market()
        client = MagicMock()
        client.get_orderbook.return_value = None

        candidates = strategy.find_candidates([market], client)
        assert len(candidates) == 0
