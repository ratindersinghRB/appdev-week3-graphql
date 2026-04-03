"""Tests for Portfolio — positions, P&L, stop-loss detection."""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from portfolio import Portfolio


@pytest.fixture
def portfolio(tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    import config
    monkeypatch.setattr(config, "LOG_DIR", str(tmp_path))
    monkeypatch.setattr(config, "DECISIONS_LOG", str(tmp_path / "decisions.jsonl"))
    monkeypatch.setattr(config, "TRADES_LOG", str(tmp_path / "trades.jsonl"))
    return Portfolio(starting_balance_usdc=1000.0)


class TestOpenClosePosition:
    def test_open_increases_count(self, portfolio):
        portfolio.open_position("mkt1", "tok1", "YES", 10.0, 0.50)
        assert portfolio.position_count == 1

    def test_close_decreases_count(self, portfolio):
        portfolio.open_position("mkt1", "tok1", "YES", 10.0, 0.50)
        portfolio.close_position("mkt1", 0.60)
        assert portfolio.position_count == 0

    def test_close_returns_correct_pnl(self, portfolio):
        portfolio.open_position("mkt1", "tok1", "YES", 10.0, 0.50)
        pnl = portfolio.close_position("mkt1", 0.60)
        # (0.60 - 0.50) × 10 shares = $1.00
        assert pnl == pytest.approx(1.00, abs=1e-6)

    def test_close_nonexistent_returns_none(self, portfolio):
        result = portfolio.close_position("mkt_unknown", 0.60)
        assert result is None


class TestPnL:
    def test_unrealised_pnl_up(self, portfolio):
        portfolio.open_position("mkt1", "tok1", "YES", 10.0, 0.50)
        portfolio.update_price("mkt1", 0.70)
        assert portfolio.get_unrealised_pnl() == pytest.approx(2.00, abs=1e-6)

    def test_unrealised_pnl_down(self, portfolio):
        portfolio.open_position("mkt1", "tok1", "YES", 10.0, 0.50)
        portfolio.update_price("mkt1", 0.30)
        assert portfolio.get_unrealised_pnl() == pytest.approx(-2.00, abs=1e-6)

    def test_daily_pnl_includes_realised(self, portfolio):
        portfolio.open_position("mkt1", "tok1", "YES", 10.0, 0.50)
        portfolio.close_position("mkt1", 0.60)
        # Realised = +1.0, no open positions
        assert portfolio.get_daily_pnl() == pytest.approx(1.00, abs=1e-6)


class TestStopLoss:
    def test_stop_loss_triggered(self, portfolio):
        import config
        portfolio.open_position("mkt1", "tok1", "YES", 10.0, 0.50)
        # Set price to trigger stop (loss > 40%)
        portfolio.update_price("mkt1", 0.50 * (1 - config.STOP_LOSS_PCT - 0.01))
        hits = portfolio.check_stop_losses()
        assert "mkt1" in hits

    def test_stop_loss_not_triggered_within_limit(self, portfolio):
        portfolio.open_position("mkt1", "tok1", "YES", 10.0, 0.50)
        portfolio.update_price("mkt1", 0.40)  # -20% → within -40% limit
        hits = portfolio.check_stop_losses()
        assert hits == []


class TestDailyLossLimit:
    def test_limit_not_breached_initially(self, portfolio):
        assert portfolio.is_daily_loss_limit_breached(1000.0) is False

    def test_limit_breached_after_large_loss(self, portfolio):
        import config
        portfolio._realised_today = -(config.DAILY_LOSS_LIMIT_PCT * 1000.0 + 1)
        assert portfolio.is_daily_loss_limit_breached(1000.0) is True
