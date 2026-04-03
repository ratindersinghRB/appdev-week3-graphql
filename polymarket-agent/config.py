"""
Central configuration for the Polymarket Claude trading agent.
All tunable constants live here. Secrets are loaded from .env.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Network / exchange
# ---------------------------------------------------------------------------
CLOB_HOST = "https://clob.polymarket.com"
GAMMA_HOST = "https://gamma-api.polymarket.com"
CHAIN_ID = 137  # Polygon mainnet

# ---------------------------------------------------------------------------
# Claude / Anthropic
# ---------------------------------------------------------------------------
CLAUDE_MODEL = "claude-sonnet-4-6"
CLAUDE_MAX_TOKENS = 4096
# Extended thinking budget — must be >= 1024 and < CLAUDE_MAX_TOKENS
CLAUDE_THINKING_BUDGET = 3000

# ---------------------------------------------------------------------------
# Risk management
# ---------------------------------------------------------------------------
# Maximum fraction of portfolio allocated to a single trade
MAX_POSITION_PCT = 0.02          # 2%

# Hard cap on simultaneous open positions
MAX_CONCURRENT_POSITIONS = 10

# Exit a position when its value drops this fraction from entry
STOP_LOSS_PCT = 0.40             # -40%

# Halt all trading when daily P&L falls below this fraction of starting balance
DAILY_LOSS_LIMIT_PCT = 0.05      # -5%

# Minimum USD liquidity in the orderbook before we'll trade a market
MIN_LIQUIDITY_USD = 1_000.0

# Fractional Kelly multiplier (0.25 = quarter Kelly — conservative & safe)
KELLY_FRACTION = 0.25

# Minimum order size accepted by Polymarket CLOB (in USDC)
MIN_ORDER_SIZE_USD = 1.0

# ---------------------------------------------------------------------------
# Strategy parameters
# ---------------------------------------------------------------------------
# Value trading: minimum probability edge over market price to enter
VALUE_TRADE_MIN_EDGE = 0.12      # 12%

# Arbitrage: enter when YES + NO prices sum to less than this
ARBITRAGE_MAX_SUM = 0.97         # locks in ≥ 3 cents guaranteed profit

# Spread filter: skip markets with bid-ask spread wider than this
MAX_SPREAD_PCT = 0.05            # 5%

# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------
SCAN_INTERVAL_SECONDS = 300      # 5 minutes between scans
MAX_MARKETS_PER_SCAN = 50        # cap to control Claude API cost

# DRY_RUN = True  →  all logic runs but NO real orders are placed.
# Flip to False only when you are ready for live trading.
DRY_RUN = os.getenv("DRY_RUN", "true").lower() != "false"

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_DIR = "logs"
DECISIONS_LOG = f"{LOG_DIR}/decisions.jsonl"
TRADES_LOG = f"{LOG_DIR}/trades.jsonl"

# ---------------------------------------------------------------------------
# Secrets — loaded from .env, never hardcoded
# ---------------------------------------------------------------------------
PRIVATE_KEY: str = os.getenv("POLYMARKET_PRIVATE_KEY", "")
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")


def validate_config() -> None:
    """Raise if required secrets are missing."""
    missing = []
    if not PRIVATE_KEY:
        missing.append("POLYMARKET_PRIVATE_KEY")
    if not ANTHROPIC_API_KEY:
        missing.append("ANTHROPIC_API_KEY")
    if missing:
        raise EnvironmentError(
            f"Missing required environment variables: {', '.join(missing)}. "
            "Copy .env.sample → .env and fill in your keys."
        )
