"""Tests for RiskManager — Kelly sizing, trade validation, liquidity checks."""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from risk_manager import RiskManager
from portfolio import Portfolio


@pytest.fixture
def risk():
    return RiskManager()


@pytest.fixture
def portfolio():
    return Portfolio(starting_balance_usdc=1000.0)


class TestKellySize:
    def test_positive_edge_returns_positive_size(self, risk):
        # prob=0.70, price=0.50 → edge exists → positive size
        size = risk.kelly_size(prob=0.70, price=0.50, bankroll=1000.0)
        assert size > 0

    def test_negative_edge_returns_zero(self, risk):
        # prob=0.40, price=0.60 → negative edge → don't trade
        size = risk.kelly_size(prob=0.40, price=0.60, bankroll=1000.0)
        assert size == 0.0

    def test_zero_bankroll_returns_zero(self, risk):
        size = risk.kelly_size(prob=0.80, price=0.50, bankroll=0.0)
        assert size == 0.0

    def test_boundary_price_zero(self, risk):
        size = risk.kelly_size(prob=0.80, price=0.0, bankroll=1000.0)
        assert size == 0.0

    def test_boundary_price_one(self, risk):
        size = risk.kelly_size(prob=0.80, price=1.0, bankroll=1000.0)
        assert size == 0.0

    def test_kelly_fraction_applied(self, risk):
        import config
        # Full Kelly for prob=1.0, price=0.5 → f*=1.0 → size = 0.25 × bankroll
        # (prob close to 1 for a sanity check on fractional scaling)
        size_big = risk.kelly_size(prob=0.90, price=0.50, bankroll=1000.0)
        size_small = risk.kelly_size(prob=0.90, price=0.50, bankroll=500.0)
        assert abs(size_big / size_small - 2.0) < 0.01  # linear in bankroll

    def test_size_capped_by_kelly_fraction(self, risk):
        import config
        # Even with very favourable odds, fractional Kelly caps the bet
        size = risk.kelly_size(prob=0.99, price=0.01, bankroll=1000.0)
        # Full Kelly on such odds would be huge; fractional Kelly should be < bankroll
        assert size < 1000.0


class TestValidateTrade:
    def test_approve_normal_trade(self, risk, portfolio):
        ok, sz = risk.validate_trade("mkt1", 10.0, portfolio, bankroll=1000.0)
        assert ok is True
        assert sz > 0

    def test_cap_at_max_position_pct(self, risk, portfolio):
        import config
        # Request 50x the cap; should be capped at 2% × 1000 = $20
        ok, sz = risk.validate_trade("mkt1", 5000.0, portfolio, bankroll=1000.0)
        assert ok is True
        assert sz == pytest.approx(config.MAX_POSITION_PCT * 1000.0, abs=0.01)

    def test_reject_below_min_order_size(self, risk, portfolio):
        import config
        # Request size that after capping falls below MIN_ORDER_SIZE_USD
        ok, sz = risk.validate_trade("mkt1", 0.01, portfolio, bankroll=0.10)
        assert ok is False

    def test_reject_when_daily_loss_limit_breached(self, risk, portfolio):
        import config
        # Manually set a large daily loss
        portfolio._realised_today = -(config.DAILY_LOSS_LIMIT_PCT * 1000.0 + 1)
        ok, sz = risk.validate_trade("mkt1", 10.0, portfolio, bankroll=1000.0)
        assert ok is False

    def test_reject_when_max_concurrent_positions_reached(self, risk, portfolio):
        import config
        # Fill up to max
        for i in range(config.MAX_CONCURRENT_POSITIONS):
            portfolio.open_position(f"mkt{i}", f"tok{i}", "YES", 1.0, 0.5)
        # Now try to open an additional position on a NEW market
        ok, sz = risk.validate_trade("mkt_new", 10.0, portfolio, bankroll=1000.0)
        assert ok is False

    def test_allow_adding_to_existing_position(self, risk, portfolio):
        import config
        # Fill up to max
        for i in range(config.MAX_CONCURRENT_POSITIONS):
            portfolio.open_position(f"mkt{i}", f"tok{i}", "YES", 1.0, 0.5)
        # Adding to an already-open market should be allowed
        ok, sz = risk.validate_trade("mkt0", 10.0, portfolio, bankroll=1000.0)
        assert ok is True
