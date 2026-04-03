"""
Dry-run integration test.

Verifies that the agent's core decision logic (risk checks, strategy
filtering, Claude decision routing) works end-to-end without connecting
to Polymarket or calling the real Claude API.

All exchange and Claude calls are mocked.
"""

import pytest
from unittest.mock import MagicMock, patch
import sys
import os
import asyncio

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import config


@pytest.fixture(autouse=True)
def dry_run_mode(monkeypatch):
    """Force DRY_RUN=True and stub out config validation for all tests."""
    monkeypatch.setattr(config, "DRY_RUN", True)
    monkeypatch.setattr(config, "PRIVATE_KEY", "0xtest")
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "sk-ant-test")
    # validate_config checks these attrs — they're now set, so patch is enough


@pytest.fixture
def mock_exchange():
    client = MagicMock()
    client.get_balance_usdc.return_value = 1000.0
    client.get_positions.return_value = []
    client.get_markets.return_value = []
    return client


@pytest.fixture
def mock_claude_decision():
    """A Claude decision that recommends buying YES with high confidence."""
    return {
        "action": "buy_yes",
        "estimated_probability": 0.75,
        "confidence": "high",
        "reasoning": "Strong fundamentals point to YES outcome.",
        "suggested_size_usd": 10.0,
    }


class TestDryRunNoOrders:
    """Verify that DRY_RUN=True prevents any real orders from being placed."""

    def test_place_order_not_called_in_dry_run(self, mock_exchange):
        """Even with a strong signal, no orders are placed in dry-run mode."""
        from polymarket_client import Market, Orderbook

        market = Market(
            market_id="mkt1",
            question="Will it happen?",
            yes_token_id="yes_tok",
            no_token_id="no_tok",
            volume_usd=100_000.0,
            active=True,
            closed=False,
        )
        mock_exchange.get_markets.return_value = [market]
        mock_exchange.get_orderbook.return_value = Orderbook(
            market_id="mkt1",
            yes_best_bid=0.48,
            yes_best_ask=0.50,
            no_best_bid=0.48,
            no_best_ask=0.50,
            yes_liquidity_usd=5000.0,
            no_liquidity_usd=5000.0,
        )

        # Mock the Claude advisor
        mock_advisor = MagicMock()
        mock_advisor.evaluate_market.return_value = {
            "action": "buy_yes",
            "estimated_probability": 0.80,  # large edge over 0.50
            "confidence": "high",
            "reasoning": "Strong YES signal.",
        }

        with patch("agent.PolymarketClient", return_value=mock_exchange), \
             patch("agent.ClaudeAdvisor", return_value=mock_advisor):
            from agent import PolymarketAgent
            agent = PolymarketAgent(dry_run=True)
            asyncio.run(agent._scan())

        mock_exchange.place_order.assert_not_called()

    def test_decisions_logged_even_in_dry_run(self, tmp_path, monkeypatch, mock_exchange):
        """Decisions are written to the log file even without live orders."""
        monkeypatch.setattr(config, "LOG_DIR", str(tmp_path))
        monkeypatch.setattr(config, "DECISIONS_LOG", str(tmp_path / "decisions.jsonl"))
        monkeypatch.setattr(config, "TRADES_LOG", str(tmp_path / "trades.jsonl"))

        from polymarket_client import Market, Orderbook

        market = Market(
            market_id="mkt1",
            question="Will it happen?",
            yes_token_id="yes_tok",
            no_token_id="no_tok",
            volume_usd=100_000.0,
            active=True,
            closed=False,
        )
        mock_exchange.get_markets.return_value = [market]
        mock_exchange.get_orderbook.return_value = Orderbook(
            market_id="mkt1",
            yes_best_bid=0.48,
            yes_best_ask=0.50,
            no_best_bid=0.48,
            no_best_ask=0.50,
            yes_liquidity_usd=5000.0,
            no_liquidity_usd=5000.0,
        )

        mock_advisor = MagicMock()
        mock_advisor.evaluate_market.return_value = {
            "action": "buy_yes",
            "estimated_probability": 0.80,
            "confidence": "high",
            "reasoning": "Strong signal.",
        }

        with patch("agent.PolymarketClient", return_value=mock_exchange), \
             patch("agent.ClaudeAdvisor", return_value=mock_advisor):
            from agent import PolymarketAgent
            agent = PolymarketAgent(dry_run=True)
            asyncio.run(agent._scan())

        decisions_file = tmp_path / "decisions.jsonl"
        assert decisions_file.exists()
        lines = decisions_file.read_text().strip().splitlines()
        assert len(lines) >= 1

        import json
        decision = json.loads(lines[0])
        assert decision["dry_run"] is True
        assert decision["market_id"] == "mkt1"


class TestAgentSkipsLowConfidence:
    """Agent must not trade on low-confidence Claude decisions."""

    def test_skip_on_low_confidence(self, mock_exchange):
        from polymarket_client import Market, Orderbook

        market = Market(
            market_id="mkt1",
            question="Will it happen?",
            yes_token_id="yes_tok",
            no_token_id="no_tok",
            volume_usd=100_000.0,
            active=True,
            closed=False,
        )
        mock_exchange.get_markets.return_value = [market]
        mock_exchange.get_orderbook.return_value = Orderbook(
            market_id="mkt1",
            yes_best_bid=0.48,
            yes_best_ask=0.50,
            no_best_bid=0.48,
            no_best_ask=0.50,
            yes_liquidity_usd=5000.0,
            no_liquidity_usd=5000.0,
        )

        mock_advisor = MagicMock()
        mock_advisor.evaluate_market.return_value = {
            "action": "buy_yes",
            "estimated_probability": 0.80,
            "confidence": "low",  # low confidence → must skip
            "reasoning": "Not sure.",
        }

        with patch("agent.PolymarketClient", return_value=mock_exchange), \
             patch("agent.ClaudeAdvisor", return_value=mock_advisor):
            from agent import PolymarketAgent
            agent = PolymarketAgent(dry_run=True)
            asyncio.run(agent._scan())

        mock_exchange.place_order.assert_not_called()


class TestAgentSkipsInsufficientEdge:
    """Agent must not trade when Claude's probability is close to market price."""

    def test_skip_when_edge_below_threshold(self, mock_exchange):
        from polymarket_client import Market, Orderbook

        market = Market(
            market_id="mkt1",
            question="Will it happen?",
            yes_token_id="yes_tok",
            no_token_id="no_tok",
            volume_usd=100_000.0,
            active=True,
            closed=False,
        )
        mock_exchange.get_markets.return_value = [market]
        # YES mid = 0.50
        mock_exchange.get_orderbook.return_value = Orderbook(
            market_id="mkt1",
            yes_best_bid=0.49,
            yes_best_ask=0.51,
            no_best_bid=0.49,
            no_best_ask=0.51,
            yes_liquidity_usd=5000.0,
            no_liquidity_usd=5000.0,
        )

        mock_advisor = MagicMock()
        # Claude says 0.55 vs market 0.50 → edge = 5% < 12% threshold
        mock_advisor.evaluate_market.return_value = {
            "action": "buy_yes",
            "estimated_probability": 0.55,
            "confidence": "high",
            "reasoning": "Slight lean YES.",
        }

        with patch("agent.PolymarketClient", return_value=mock_exchange), \
             patch("agent.ClaudeAdvisor", return_value=mock_advisor):
            from agent import PolymarketAgent
            agent = PolymarketAgent(dry_run=True)
            asyncio.run(agent._scan())

        mock_exchange.place_order.assert_not_called()
