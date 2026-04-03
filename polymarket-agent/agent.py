"""
Polymarket Claude Trading Agent — main entry point.

Runs a continuous scan loop:
  1. Check daily loss limit (halt if breached)
  2. Monitor open positions for stop-losses
  3. Scan for arbitrage opportunities (mechanical, no Claude)
  4. Evaluate liquid markets with Claude (value trading)
  5. Execute approved trades via the CLOB

Claude is invoked with adaptive thinking and forced to respond via
tool_use so that every decision is structured and auditable.

Usage:
    python agent.py                  # dry-run (safe default)
    DRY_RUN=false python agent.py    # live trading
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from dataclasses import asdict
from datetime import date, datetime
from typing import Any

import anthropic

import config
from polymarket_client import Market, PolymarketClient
from portfolio import Portfolio
from risk_manager import RiskManager
from strategies.arbitrage import ArbitrageStrategy
from strategies.value_trading import MarketCandidate, ValueTradingStrategy

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

os.makedirs(config.LOG_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(f"{config.LOG_DIR}/agent.log"),
    ],
)
logger = logging.getLogger("agent")


# ---------------------------------------------------------------------------
# Claude tool definition — submit_trade_decision
# ---------------------------------------------------------------------------

TRADE_DECISION_TOOL: dict[str, Any] = {
    "name": "submit_trade_decision",
    "description": (
        "Submit a structured trade decision for this prediction market. "
        "You MUST call this tool. Never respond with plain text."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["buy_yes", "buy_no", "skip"],
                "description": "Trade action: buy the YES token, buy the NO token, or skip.",
            },
            "estimated_probability": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "description": (
                    "Your best estimate of the true probability that the YES "
                    "outcome occurs, from 0.0 to 1.0."
                ),
            },
            "confidence": {
                "type": "string",
                "enum": ["low", "medium", "high"],
                "description": (
                    "How confident you are in your probability estimate. "
                    "Low confidence → skip the trade."
                ),
            },
            "reasoning": {
                "type": "string",
                "description": "Concise explanation of your reasoning (1-3 sentences).",
            },
            "suggested_size_usd": {
                "type": "number",
                "description": (
                    "Optional suggested notional USD position size, before "
                    "risk-manager caps are applied."
                ),
            },
        },
        "required": ["action", "estimated_probability", "confidence", "reasoning"],
        "additionalProperties": False,
    },
}


# ---------------------------------------------------------------------------
# Claude inference
# ---------------------------------------------------------------------------

class ClaudeAdvisor:
    """
    Wraps the Anthropic client and provides a single method to evaluate
    a market opportunity.

    Uses claude-opus-4-6 with adaptive thinking so Claude deeply reasons
    about each market before committing to a structured decision.
    """

    def __init__(self) -> None:
        self._client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)

    def evaluate_market(self, candidate: MarketCandidate) -> dict:
        """
        Ask Claude to evaluate a candidate market and return a trade decision.

        Returns the parsed tool_use input dict with keys:
            action, estimated_probability, confidence, reasoning,
            suggested_size_usd (optional)
        """
        prompt = (
            f"Today is {date.today()}.\n\n"
            f"**Prediction market:** {candidate.market.question}\n\n"
            f"**Current prices (mid-market):**\n"
            f"  YES: {candidate.yes_price:.4f}  ({candidate.yes_price * 100:.1f}¢)\n"
            f"  NO:  {candidate.no_price:.4f}  ({candidate.no_price * 100:.1f}¢)\n\n"
            f"**Market volume:** ${candidate.market.volume_usd:,.0f}\n"
            f"**Spread:** {candidate.orderbook.spread_pct * 100:.2f}%\n\n"
            "Using your knowledge, estimate the true probability that the YES "
            "outcome occurs. Compare your estimate to the current market price "
            "and decide whether to buy YES (price underestimates probability), "
            "buy NO (price overestimates probability), or skip if there is no "
            f"clear edge of at least {config.VALUE_TRADE_MIN_EDGE * 100:.0f}%.\n\n"
            "Call submit_trade_decision with your decision."
        )

        try:
            response = self._client.messages.create(
                model="claude-opus-4-6",
                max_tokens=4096,
                thinking={"type": "adaptive"},
                tools=[TRADE_DECISION_TOOL],
                tool_choice={"type": "tool", "name": "submit_trade_decision"},
                messages=[{"role": "user", "content": prompt}],
            )
        except anthropic.APIError as exc:
            logger.error("Claude API error evaluating %s: %s", candidate.market.question[:60], exc)
            return {
                "action": "skip",
                "estimated_probability": 0.5,
                "confidence": "low",
                "reasoning": f"Claude API error: {exc}",
            }

        # Extract the tool_use block
        for block in response.content:
            if block.type == "tool_use" and block.name == "submit_trade_decision":
                return block.input  # type: ignore[return-value]

        logger.warning("Claude did not call submit_trade_decision — defaulting to skip")
        return {
            "action": "skip",
            "estimated_probability": 0.5,
            "confidence": "low",
            "reasoning": "No tool_use block returned.",
        }


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class PolymarketAgent:
    """
    Main trading agent.  Orchestrates all components.

    Args:
        dry_run: If True (default), log all decisions but place no real orders.
    """

    def __init__(self, dry_run: bool = config.DRY_RUN) -> None:
        self.dry_run = dry_run
        logger.info("=== Polymarket Claude Agent ===")
        logger.info("DRY_RUN=%s", dry_run)

        config.validate_config()

        self.exchange = PolymarketClient()
        self.portfolio = Portfolio()
        self.risk = RiskManager()
        self.claude = ClaudeAdvisor()
        self.arb_strategy = ArbitrageStrategy()
        self.value_strategy = ValueTradingStrategy()

        # Fetch starting balance once; used for risk % calculations
        self.bankroll = self.exchange.get_balance_usdc()
        logger.info("Starting bankroll: $%.2f USDC", self.bankroll)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(self) -> None:
        """Run the agent loop indefinitely."""
        logger.info("Agent loop started. Scan interval: %ds", config.SCAN_INTERVAL_SECONDS)
        while True:
            try:
                await self._scan()
            except Exception as exc:
                logger.exception("Unhandled error in scan: %s", exc)
            logger.info("Sleeping %ds until next scan…", config.SCAN_INTERVAL_SECONDS)
            await asyncio.sleep(config.SCAN_INTERVAL_SECONDS)

    def run_once(self) -> None:
        """Run a single scan (useful for testing / cron jobs)."""
        asyncio.run(self._scan())

    # ------------------------------------------------------------------
    # Core scan loop
    # ------------------------------------------------------------------

    async def _scan(self) -> None:
        logger.info("--- Scan started at %s ---", datetime.utcnow().isoformat())

        # Refresh bankroll from exchange
        current_balance = self.exchange.get_balance_usdc()
        if current_balance > 0:
            self.bankroll = current_balance

        # 1. Daily loss limit check
        if self.portfolio.is_daily_loss_limit_breached(self.bankroll):
            daily_pnl = self.portfolio.get_daily_pnl()
            logger.warning(
                "Daily loss limit breached (P&L=%.2f). Halting trading for today.",
                daily_pnl,
            )
            return

        # 2. Stop-loss monitoring
        await self._handle_stop_losses()

        # 3. Fetch markets
        markets = self.exchange.get_markets(limit=config.MAX_MARKETS_PER_SCAN)
        if not markets:
            logger.warning("No markets returned from exchange.")
            return
        logger.info("Fetched %d markets.", len(markets))

        # 4. Arbitrage scan (no Claude needed)
        self._handle_arbitrage(markets)

        # 5. Value trading (Claude-powered)
        await self._handle_value_trading(markets)

        logger.info(
            "--- Scan complete. Positions: %d | Daily P&L: $%.2f ---",
            self.portfolio.position_count,
            self.portfolio.get_daily_pnl(),
        )

    # ------------------------------------------------------------------
    # Stop-loss handler
    # ------------------------------------------------------------------

    async def _handle_stop_losses(self) -> None:
        # Refresh position prices from exchange
        live_positions = self.exchange.get_positions()
        price_map = {p.market_id: p.current_price for p in live_positions}
        self.portfolio.update_prices(price_map)

        for market_id in self.portfolio.check_stop_losses():
            pos = self.portfolio.open_positions.get(market_id)
            if pos is None:
                continue
            logger.warning("Exiting position %s at stop-loss.", market_id)
            if not self.dry_run:
                # Sell at best available price (FOK market order)
                self.exchange.place_order(
                    token_id=pos.token_id,
                    side="SELL",
                    price=pos.current_price,
                    size_usdc=pos.current_value_usd,
                    order_type="FOK",
                )
            self.portfolio.close_position(market_id, pos.current_price)

    # ------------------------------------------------------------------
    # Arbitrage handler
    # ------------------------------------------------------------------

    def _handle_arbitrage(self, markets: list[Market]) -> None:
        opportunities = self.arb_strategy.scan(markets, self.exchange)
        if not opportunities:
            logger.info("No arbitrage opportunities found.")
            return

        for opp in opportunities:
            logger.info(
                "Arbitrage: %s | profit=%.2f%%",
                opp.market.question[:60], opp.profit_pct * 100,
            )

            # Size each leg using near-certain probability
            size = self.risk.kelly_size(0.99, opp.sum_price / 2, self.bankroll)
            ok, size = self.risk.validate_trade(
                opp.market.market_id, size, self.portfolio, self.bankroll,
            )
            if not ok:
                continue

            # Check liquidity on both legs
            if not self.risk.check_liquidity(opp.orderbook, "YES"):
                continue
            if not self.risk.check_liquidity(opp.orderbook, "NO"):
                continue

            decision_log = {
                "timestamp": datetime.utcnow().isoformat(),
                "strategy": "arbitrage",
                "market_id": opp.market.market_id,
                "question": opp.market.question,
                "yes_ask": opp.yes_ask,
                "no_ask": opp.no_ask,
                "profit_pct": opp.profit_pct,
                "size_usd": size,
                "dry_run": self.dry_run,
            }
            self.portfolio.record_decision(decision_log)

            if self.dry_run:
                logger.info("[DRY RUN] Would place arbitrage orders for %s", opp.market.question[:60])
                continue

            # Buy YES leg
            yes_result = self.exchange.place_order(
                token_id=opp.market.yes_token_id,
                side="BUY",
                price=opp.yes_ask,
                size_usdc=size / 2,
                order_type="GTC",
            )
            # Buy NO leg
            no_result = self.exchange.place_order(
                token_id=opp.market.no_token_id,
                side="BUY",
                price=opp.no_ask,
                size_usdc=size / 2,
                order_type="GTC",
            )

            if yes_result.success and no_result.success:
                self.portfolio.open_position(
                    market_id=opp.market.market_id,
                    token_id=opp.market.yes_token_id,
                    side="ARB",
                    size_shares=(size / 2) / opp.yes_ask,
                    entry_price=opp.yes_ask,
                )

    # ------------------------------------------------------------------
    # Value trading handler
    # ------------------------------------------------------------------

    async def _handle_value_trading(self, markets: list[Market]) -> None:
        candidates = self.value_strategy.find_candidates(markets, self.exchange)
        if not candidates:
            logger.info("No value trading candidates after pre-filter.")
            return

        logger.info("Evaluating %d candidates with Claude…", len(candidates))

        for candidate in candidates:
            decision = self.claude.evaluate_market(candidate)
            await asyncio.sleep(0)  # yield to event loop between API calls

            action = decision.get("action", "skip")
            prob = float(decision.get("estimated_probability", 0.5))
            confidence = decision.get("confidence", "low")
            reasoning = decision.get("reasoning", "")

            logger.info(
                "Claude: %s | action=%s prob=%.3f confidence=%s",
                candidate.market.question[:60], action, prob, confidence,
            )

            # Skip if low confidence or no actionable decision
            if action == "skip" or confidence == "low":
                continue

            # Compute edge
            if action == "buy_yes":
                market_price = candidate.yes_price
                token_id = candidate.market.yes_token_id
                side_label = "YES"
            else:  # buy_no
                market_price = candidate.no_price
                token_id = candidate.market.no_token_id
                # For NO: if Claude says P(YES)=0.3, then P(NO)=0.7
                prob = 1.0 - prob
                side_label = "NO"

            edge = prob - market_price
            if edge < config.VALUE_TRADE_MIN_EDGE:
                logger.info(
                    "Edge %.1f%% below threshold %.1f%% — skipping.",
                    edge * 100, config.VALUE_TRADE_MIN_EDGE * 100,
                )
                continue

            # Kelly sizing
            size = self.risk.kelly_size(prob, market_price, self.bankroll)

            # Risk validation
            ok, size = self.risk.validate_trade(
                candidate.market.market_id, size, self.portfolio, self.bankroll,
            )
            if not ok:
                continue

            # Log decision
            decision_log = {
                "timestamp": datetime.utcnow().isoformat(),
                "strategy": "value_trading",
                "market_id": candidate.market.market_id,
                "question": candidate.market.question,
                "action": action,
                "side": side_label,
                "market_price": market_price,
                "claude_prob": prob,
                "edge_pct": round(edge * 100, 2),
                "confidence": confidence,
                "reasoning": reasoning,
                "size_usd": size,
                "dry_run": self.dry_run,
            }
            self.portfolio.record_decision(decision_log)

            logger.info(
                "Trade: %s %s | edge=%.1f%% size=$%.2f | %s",
                action.upper(), candidate.market.question[:50],
                edge * 100, size, reasoning[:80],
            )

            if self.dry_run:
                logger.info("[DRY RUN] No real order placed.")
                continue

            result = self.exchange.place_order(
                token_id=token_id,
                side="BUY",
                price=market_price,
                size_usdc=size,
                order_type="GTC",
            )

            if result.success:
                self.portfolio.open_position(
                    market_id=candidate.market.market_id,
                    token_id=token_id,
                    side=side_label,
                    size_shares=size / market_price,
                    entry_price=market_price,
                )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    agent = PolymarketAgent(dry_run=config.DRY_RUN)
    asyncio.run(agent.run())


if __name__ == "__main__":
    main()
