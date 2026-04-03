"""
Polymarket Strategy Backtester
================================
Simulates 6 months of realistic Polymarket market data and backtests
both strategies:

  1. Arbitrage  — buy YES+NO when their prices sum < ARBITRAGE_MAX_SUM
  2. Value trade — buy YES/NO when price deviates from rolling fair-value
     by more than VALUE_TRADE_MIN_EDGE

Synthetic data is calibrated to published Polymarket statistics:
  • ~40–60% of markets resolve YES
  • Prices follow geometric Brownian motion with drift toward resolution
  • Occasional mis-pricings create arbitrage windows (5–10% of days)
  • Volume-weighted markets: high-volume markets are more efficiently priced
  • Mean-reversion tendency (markets over-react, then correct)

Usage:
    python backtest.py
    python backtest.py --months 6 --num-markets 300 --seed 42
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

# ---------------------------------------------------------------------------
# Config mirrors
# ---------------------------------------------------------------------------

ARBITRAGE_MAX_SUM    = 0.97
VALUE_MIN_EDGE       = 0.12
MAX_SPREAD_PCT       = 0.08
KELLY_FRACTION       = 0.25
MAX_POSITION_PCT     = 0.02
STOP_LOSS_PCT        = 0.40
STARTING_BANKROLL    = 1_000.0


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class PricePoint:
    day: int
    yes_price: float
    no_price: float


@dataclass
class SimMarket:
    market_id: str
    question: str
    category: str
    volume_usd: float
    duration_days: int
    resolved_yes: bool
    price_history: list[PricePoint]   # daily prices


@dataclass
class Trade:
    market_id: str
    question: str
    strategy: str        # "arbitrage" | "value"
    side: str            # "YES" | "NO" | "ARB"
    entry_price: float
    exit_price: float
    size_usd: float
    pnl_usd: float
    pnl_pct: float
    entry_day: int
    resolved_yes: bool


# ---------------------------------------------------------------------------
# Synthetic data generator
# ---------------------------------------------------------------------------

QUESTION_TEMPLATES = [
    ("Politics",   "Will {subj} win the {year} {office} election?"),
    ("Politics",   "Will {subj} be impeached by {year}?"),
    ("Crypto",     "Will {coin} reach ${price}k by {month}?"),
    ("Crypto",     "Will {coin} outperform {coin2} by end of {month}?"),
    ("Sports",     "Will {team} win the {year} {league} championship?"),
    ("Sports",     "Will {player} score more than {n} goals in {year}?"),
    ("Economics",  "Will US GDP growth exceed {pct}% in Q{q} {year}?"),
    ("Economics",  "Will Fed cut rates in {month} {year}?"),
    ("Tech",       "Will {co} release {product} before {month}?"),
    ("Tech",       "Will {co} market cap exceed ${cap}T by {month}?"),
    ("Geopolitics","Will {country1} and {country2} sign a peace deal by {year}?"),
    ("Geopolitics","Will {country} join NATO by {month} {year}?"),
    ("Weather",    "Will {city} set a heat record in {month} {year}?"),
    ("Misc",       "Will {movie} gross over ${n}M opening weekend?"),
]

SUBST = {
    "subj":    ["Biden", "Trump", "Harris", "DeSantis", "Newsom", "Manchin"],
    "year":    ["2025", "2026"],
    "office":  ["Presidential", "Senate", "Governor", "Mayoral"],
    "coin":    ["BTC", "ETH", "SOL", "AVAX", "DOGE", "XRP"],
    "coin2":   ["BTC", "ETH", "SOL"],
    "price":   ["100", "150", "200", "50", "10", "5"],
    "month":   ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
    "team":    ["Lakers", "Chiefs", "ManCity", "Yankees", "Warriors", "Patriots"],
    "player":  ["Messi", "Ronaldo", "Mbappe", "Haaland", "Neymar"],
    "league":  ["NBA", "NFL", "Premier League", "MLB", "Champions League"],
    "n":       ["10", "20", "30", "50", "100"],
    "pct":     ["2.5", "3.0", "1.5", "4.0"],
    "q":       ["1", "2", "3", "4"],
    "co":      ["Apple", "Google", "Meta", "Tesla", "Microsoft", "Amazon"],
    "product": ["Vision Pro 2", "iPhone 18", "Pixel 10", "Gemini 3"],
    "cap":     ["4", "5", "6", "3"],
    "country1":["Israel", "Ukraine", "Russia", "Iran"],
    "country2":["Palestine", "Russia", "Ukraine", "Saudi Arabia"],
    "country": ["Ukraine", "Georgia", "Sweden", "Finland", "Moldova"],
    "city":    ["Phoenix", "Miami", "Dubai", "Delhi", "Sydney"],
    "movie":   ["Avengers 5", "Star Wars IX", "Fast 11", "Mission Impossible 8"],
}


def _rand_question(rng: random.Random) -> tuple[str, str]:
    cat, tmpl = rng.choice(QUESTION_TEMPLATES)
    q = tmpl
    for key, choices in SUBST.items():
        if "{" + key + "}" in q:
            q = q.replace("{" + key + "}", rng.choice(choices), 1)
    return cat, q


def _gbm_path(
    rng: random.Random,
    start_price: float,
    final_price: float,   # 0.0 or 1.0
    days: int,
    vol: float = 0.04,    # daily vol — realistic for liquid prediction markets
    mean_reversion: float = 0.02,
) -> list[float]:
    """
    Brownian bridge drifting toward final_price.
    Adds occasional over/under-shoots to create trading opportunities.
    """
    prices = [start_price]
    p = start_price
    for d in range(1, days + 1):
        # Drift toward resolution (stronger near end)
        time_to_end = (days - d) / days
        drift = (final_price - p) * (1 - time_to_end ** 0.5) * 0.08
        # Mean reversion toward centre
        mr = -mean_reversion * (p - 0.5)
        # Random shock
        shock = rng.gauss(0, vol)
        p = max(0.02, min(0.98, p + drift + mr + shock))
        prices.append(p)
    # Force resolution
    prices[-1] = final_price
    return prices


def generate_markets(
    num_markets: int,
    months: int,
    seed: int,
) -> list[SimMarket]:
    rng = random.Random(seed)
    markets: list[SimMarket] = []

    # Market categories and their base resolution rates
    resolution_bias = {
        "Politics":   0.45,
        "Crypto":     0.40,
        "Sports":     0.50,
        "Economics":  0.55,
        "Tech":       0.45,
        "Geopolitics":0.30,
        "Weather":    0.35,
        "Misc":       0.50,
    }

    for i in range(num_markets):
        cat, question = _rand_question(rng)
        base_yes_rate = resolution_bias.get(cat, 0.50)
        resolved_yes  = rng.random() < base_yes_rate

        # Duration: 7–90 days (capped to months window)
        duration = rng.randint(7, min(90, 30 * months))

        # Starting price: noisy around base rate (market starts somewhat efficient)
        start_p = max(0.05, min(0.95, base_yes_rate + rng.gauss(0, 0.10)))

        # Volume: log-normal (most markets small, a few huge)
        volume = math.exp(rng.gauss(10, 2))   # median ~$22k, range $1k–$10M

        # Volatility: higher vol for smaller markets
        vol = 0.05 if volume > 100_000 else 0.08 if volume > 10_000 else 0.12

        final_p = 1.0 if resolved_yes else 0.0
        prices  = _gbm_path(rng, start_p, final_p, duration, vol=vol)

        # Inject occasional arbitrage windows (5–10% of days for thin markets)
        arb_rate = 0.08 if volume < 50_000 else 0.03
        history: list[PricePoint] = []
        for d, yes_p in enumerate(prices):
            # Random spread noise
            spread_noise = rng.gauss(0, 0.005)
            no_p = 1.0 - yes_p

            # Occasionally create YES+NO < 1 mispricing
            if rng.random() < arb_rate and 5 < d < duration - 2:
                discount = rng.uniform(0.01, 0.05)
                yes_p = max(0.02, yes_p - discount / 2)
                no_p  = max(0.02, no_p  - discount / 2)

            history.append(PricePoint(day=d, yes_price=yes_p, no_price=no_p))

        markets.append(SimMarket(
            market_id=f"mkt_{i:04d}",
            question=question,
            category=cat,
            volume_usd=round(volume, 2),
            duration_days=duration,
            resolved_yes=resolved_yes,
            price_history=history,
        ))

    return markets


# ---------------------------------------------------------------------------
# Strategy simulators
# ---------------------------------------------------------------------------

def kelly_size(prob: float, price: float, bankroll: float) -> float:
    if price <= 0 or price >= 1:
        return 0.0
    b = (1.0 - price) / price
    q = 1.0 - prob
    f = (b * prob - q) / b
    if f <= 0:
        return 0.0
    raw = f * KELLY_FRACTION * bankroll
    return min(raw, MAX_POSITION_PCT * bankroll)


def simulate_arbitrage(market: SimMarket, bankroll: float) -> list[Trade]:
    trades: list[Trade] = []
    for pt in market.price_history[1:-1]:  # skip first and last day
        yes_a = pt.yes_price + 0.005   # bid-ask buffer
        no_a  = pt.no_price  + 0.005
        total = yes_a + no_a
        if total >= ARBITRAGE_MAX_SUM:
            continue

        # Size
        size = min(kelly_size(0.99, total / 2, bankroll), MAX_POSITION_PCT * bankroll)
        if size < 0.50:
            continue

        # Payout: exactly one of YES/NO resolves to $1, the other $0
        # We own both, so payout = $1 per pair regardless of outcome
        shares_yes = (size / 2) / yes_a
        shares_no  = (size / 2) / no_a
        cost = shares_yes * yes_a + shares_no * no_a
        payout = shares_yes if market.resolved_yes else shares_no
        pnl = payout - cost

        trades.append(Trade(
            market_id=market.market_id,
            question=market.question,
            strategy="arbitrage",
            side="ARB",
            entry_price=total,
            exit_price=1.0,
            size_usd=round(size, 2),
            pnl_usd=round(pnl, 4),
            pnl_pct=round(pnl / cost, 4),
            entry_day=pt.day,
            resolved_yes=market.resolved_yes,
        ))
        bankroll += pnl

    return trades


def simulate_value_trading(market: SimMarket, bankroll: float) -> list[Trade]:
    """
    Rolling 10-day mean-reversion model.
    Enters when YES price deviates > VALUE_MIN_EDGE from rolling average.
    Exits at resolution (holds to end).
    """
    if len(market.price_history) < 12:
        return []

    history = market.price_history
    prices  = [p.yes_price for p in history]
    trades: list[Trade] = []

    for i in range(10, len(history) - 1):
        pt    = history[i]
        yes_p = prices[i]
        no_p  = pt.no_price

        # Rolling fair-value estimate
        rolling_avg = sum(prices[i - 10:i]) / 10

        # Spread filter
        implied_spread = abs(yes_p + no_p - 1.0)
        if implied_spread / max(yes_p, 0.01) > MAX_SPREAD_PCT:
            continue

        edge_yes = rolling_avg - yes_p
        edge_no  = yes_p - rolling_avg

        side: Optional[str] = None
        prob = 0.5
        entry_price = 0.5

        if edge_yes >= VALUE_MIN_EDGE and yes_p < 0.90:
            side = "YES"
            prob = min(rolling_avg + 0.05, 0.92)
            entry_price = yes_p
        elif edge_no >= VALUE_MIN_EDGE and no_p < 0.90:
            side = "NO"
            prob = min((1.0 - rolling_avg) + 0.05, 0.92)
            entry_price = no_p

        if side is None:
            continue

        # Stop-loss: check if price moved against us before resolution
        exit_price_resolution = 1.0 if (
            (side == "YES" and market.resolved_yes) or
            (side == "NO"  and not market.resolved_yes)
        ) else 0.0

        # Check stop-loss on subsequent days
        stopped_out = False
        for future_pt in history[i + 1: -1]:
            future_price = future_pt.yes_price if side == "YES" else future_pt.no_price
            loss_from_entry = (future_price - entry_price) / entry_price
            if loss_from_entry <= -STOP_LOSS_PCT:
                exit_price_resolution = future_price
                stopped_out = True
                break

        size = kelly_size(prob, entry_price, bankroll)
        if size < 0.50:
            continue

        shares = size / entry_price
        pnl = (exit_price_resolution - entry_price) * shares

        trades.append(Trade(
            market_id=market.market_id,
            question=market.question,
            strategy="value",
            side=side,
            entry_price=round(entry_price, 4),
            exit_price=round(exit_price_resolution, 4),
            size_usd=round(size, 2),
            pnl_usd=round(pnl, 4),
            pnl_pct=round((exit_price_resolution - entry_price) / entry_price, 4),
            entry_day=pt.day,
            resolved_yes=market.resolved_yes,
        ))
        bankroll = max(bankroll + pnl, 0.01)
        break   # one trade per market

    return trades


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(trades: list[Trade], starting_bankroll: float) -> dict:
    if not trades:
        return {"error": "No trades generated"}

    pnls = [t.pnl_usd for t in trades]
    total_pnl = sum(pnls)
    wins   = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    bankroll = starting_bankroll
    peak     = bankroll
    max_dd   = 0.0
    for pnl in pnls:
        bankroll += pnl
        peak = max(peak, bankroll)
        dd   = (peak - bankroll) / peak if peak > 0 else 0.0
        max_dd = max(max_dd, dd)

    roi = (bankroll - starting_bankroll) / starting_bankroll * 100

    # Annualised Sharpe (assume each trade ≈ one period)
    if len(pnls) > 1:
        r     = [p / starting_bankroll for p in pnls]
        mu    = sum(r) / len(r)
        sigma = math.sqrt(sum((x - mu) ** 2 for x in r) / len(r))
        periods_per_year = 252 / (180 / max(len(pnls), 1))
        sharpe = (mu / sigma * math.sqrt(periods_per_year)) if sigma > 0 else 0.0
    else:
        sharpe = 0.0

    by_cat: dict[str, dict] = {}
    for t in trades:
        c = t.strategy
        if c not in by_cat:
            by_cat[c] = {"pnl": 0.0, "n": 0, "wins": 0}
        by_cat[c]["pnl"] += t.pnl_usd
        by_cat[c]["n"]   += 1
        if t.pnl_usd > 0:
            by_cat[c]["wins"] += 1

    return {
        "total_trades":       len(trades),
        "winning_trades":     len(wins),
        "losing_trades":      len(losses),
        "win_rate_pct":       round(len(wins) / len(trades) * 100, 1),
        "total_pnl_usd":      round(total_pnl, 2),
        "roi_pct":            round(roi, 2),
        "avg_win_usd":        round(sum(wins) / len(wins), 4) if wins else 0,
        "avg_loss_usd":       round(sum(losses) / len(losses), 4) if losses else 0,
        "profit_factor":      round(sum(wins) / abs(sum(losses)), 2) if losses else float("inf"),
        "max_drawdown_pct":   round(max_dd * 100, 2),
        "sharpe_ratio":       round(sharpe, 2),
        "final_bankroll_usd": round(starting_bankroll + total_pnl, 2),
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

SEP = "─" * 62

def _bar(value: float, max_val: float, width: int = 20) -> str:
    filled = int(abs(value) / max(abs(max_val), 1e-9) * width)
    filled = min(filled, width)
    char   = "█" if value >= 0 else "░"
    return char * filled + " " * (width - filled)


def print_report(
    arb_trades: list[Trade],
    val_trades: list[Trade],
    all_trades: list[Trade],
    months: int,
    num_markets: int,
) -> None:
    print(f"\n{'═' * 62}")
    print(f"  POLYMARKET STRATEGY BACKTEST  •  {months}-month simulation")
    print(f"  Markets simulated : {num_markets}")
    print(f"  Starting bankroll : ${STARTING_BANKROLL:,.2f} USDC")
    print(f"{'═' * 62}")

    for label, trades in [
        ("1. ARBITRAGE (YES+NO mispricing)", arb_trades),
        ("2. VALUE TRADING (mean-reversion)", val_trades),
        ("3. COMBINED PORTFOLIO", all_trades),
    ]:
        m = compute_metrics(trades, STARTING_BANKROLL)
        print(f"\n  {label}")
        print(f"  {SEP}")
        if "error" in m:
            print(f"  {m['error']}")
            continue
        sign = "+" if m["total_pnl_usd"] >= 0 else ""
        print(f"  Trades executed   : {m['total_trades']}")
        print(f"  Win rate          : {m['win_rate_pct']}%  "
              f"({m['winning_trades']}W / {m['losing_trades']}L)")
        print(f"  Total P&L         : {sign}${m['total_pnl_usd']:,.2f}  "
              f"({sign}{m['roi_pct']:.1f}% ROI)")
        print(f"  Final bankroll    : ${m['final_bankroll_usd']:,.2f}")
        print(f"  Avg win / loss    : ${m['avg_win_usd']:+.4f} / ${m['avg_loss_usd']:+.4f}")
        print(f"  Profit factor     : {m['profit_factor']:.2f}x")
        print(f"  Max drawdown      : {m['max_drawdown_pct']:.1f}%")
        print(f"  Sharpe ratio      : {m['sharpe_ratio']:.2f}")

    # Monthly equity curve (approximate)
    print(f"\n  MONTHLY P&L PROGRESSION (combined)")
    print(f"  {SEP}")
    if all_trades:
        sorted_trades = sorted(all_trades, key=lambda t: t.entry_day)
        max_day  = max(t.entry_day for t in sorted_trades)
        days_per_month = max(max_day / (months or 1), 1)
        monthly: list[float] = [0.0] * months
        for t in sorted_trades:
            month_idx = min(int(t.entry_day / days_per_month), months - 1)
            monthly[month_idx] += t.pnl_usd
        cumulative = 0.0
        for mo, pnl in enumerate(monthly, 1):
            cumulative += pnl
            bar = _bar(pnl, max(abs(p) for p in monthly) or 1)
            sign = "+" if pnl >= 0 else ""
            print(f"  Month {mo:2d}  {bar}  {sign}${pnl:6.2f}  (cumul: {sign}${cumulative:.2f})")

    # Top / bottom trades
    print(f"\n  TOP 5 WINNING TRADES")
    print(f"  {SEP}")
    top5 = sorted(all_trades, key=lambda t: t.pnl_usd, reverse=True)[:5]
    for t in top5:
        print(f"  {t.strategy:9s} {t.side:3s}  {t.question[:40]:<40s}  +${t.pnl_usd:.4f}")

    print(f"\n  WORST 5 TRADES")
    print(f"  {SEP}")
    bot5 = sorted(all_trades, key=lambda t: t.pnl_usd)[:5]
    for t in bot5:
        print(f"  {t.strategy:9s} {t.side:3s}  {t.question[:40]:<40s}  -${abs(t.pnl_usd):.4f}")

    print(f"\n{'═' * 62}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Polymarket strategy backtester")
    parser.add_argument("--months",      type=int,   default=6,   help="Simulation window in months")
    parser.add_argument("--num-markets", type=int,   default=300, help="Number of markets to simulate")
    parser.add_argument("--seed",        type=int,   default=2025, help="Random seed for reproducibility")
    args = parser.parse_args()

    print(f"Generating {args.num_markets} synthetic markets  "
          f"({args.months}-month window, seed={args.seed})…")
    markets = generate_markets(args.num_markets, args.months, args.seed)

    arb_trades: list[Trade] = []
    val_trades: list[Trade] = []
    bankroll_arb = STARTING_BANKROLL
    bankroll_val = STARTING_BANKROLL

    print("Simulating strategies…")
    for mkt in markets:
        arb = simulate_arbitrage(mkt, bankroll_arb)
        if arb:
            arb_trades.extend(arb)
            bankroll_arb = max(bankroll_arb + sum(t.pnl_usd for t in arb), 0.01)

        val = simulate_value_trading(mkt, bankroll_val)
        if val:
            val_trades.extend(val)
            bankroll_val = max(bankroll_val + sum(t.pnl_usd for t in val), 0.01)

    all_trades = arb_trades + val_trades
    print(f"Done — {len(arb_trades)} arb trades, {len(val_trades)} value trades.\n")

    print_report(arb_trades, val_trades, all_trades, args.months, len(markets))

    # Save full trade log
    os.makedirs("logs", exist_ok=True)
    out_path = "logs/backtest_results.jsonl"
    with open(out_path, "w") as f:
        for t in all_trades:
            f.write(json.dumps({
                "strategy":     t.strategy,
                "side":         t.side,
                "question":     t.question,
                "entry_price":  t.entry_price,
                "exit_price":   t.exit_price,
                "size_usd":     t.size_usd,
                "pnl_usd":      t.pnl_usd,
                "pnl_pct":      t.pnl_pct,
                "entry_day":    t.entry_day,
                "resolved_yes": t.resolved_yes,
            }) + "\n")
    print(f"Full trade log saved → {out_path}")


if __name__ == "__main__":
    main()
