# =============================================================================
#  NIFTY 7-DTE SHORT IRON BUTTERFLY  —  BACKTEST  (Google Colab)
# =============================================================================
#
#  STRATEGY STRUCTURE
#  ------------------
#  SELL ATM Call  +  SELL ATM Put    (collect straddle premium)
#  BUY  2SD Call  +  BUY  2SD Put    (protection wings)
#
#  This is a SHORT IRON BUTTERFLY — risk is CAPPED on both sides.
#
#  ENTRY    : DTE=7 day (Thu Apr-Aug 2025, Tue Sep 2025+) at 15:25
#  HOLD     : Through the week, no stops, no adjustments
#  EXIT     : Expiry day EOD settlement  (7 calendar days)
#
#  P&L FORMULA:
#    Net Premium  = (Straddle x (1-slip)) - (Wings x (1+slip))
#    Move         = |Settlement - ATM|
#    Effective    = min(Move, 2SD_distance)      <- wings cap the loss
#    P&L pts      = Net Premium - Effective Move
#    P&L Rs       = P&L pts x lots x lot_size
#
#  2SD WING CALCULATION (Brenner-Subrahmanyam — no Black-Scholes needed):
#    1SD = straddle / 0.7979
#    2SD = 2 x 1SD
#    Upper wing strike = round(ATM + 2SD, 50)
#    Lower wing strike = round(ATM - 2SD, 50)
#
#  ENTRY FILTERS:
#    Coverage %   : MIN_COV_PCT <= straddle/ATM*100 <= MAX_COV_PCT
#    Trend filter : skip if |3-day NIFTY move| > TREND_FILTER
#
#  HOW TO USE IN COLAB
#  -------------------
#  1. Upload nifty_chain_next.db via the Files panel (left sidebar)
#  2. Run this entire cell — all output prints below
#
# =============================================================================

import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, date
import warnings
warnings.filterwarnings("ignore")

try:
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False

# =============================================================================
#  CONFIG  — tweak these to explore
# =============================================================================

DB_PATH = "/nifty_chain_next.db"   # path in Colab after upload

# Capital & sizing
CAPITAL      = 300_000
LOT_SIZE     = 65
MAX_LOTS     = 1
SLIPPAGE     = 0.005               # 0.5% per leg

# Entry filters
MIN_COV_PCT  = 1.05                # skip if straddle/ATM*100 < 1.05%  (too cheap)
MAX_COV_PCT  = 1.50                # skip if straddle/ATM*100 > 1.50%  (too expensive)
TREND_FILTER = 0.015               # skip if |3-day move| > 1.5%

# Hedge wing config
STRIKE_STEP  = 50                  # NIFTY strike interval
SD_MULT      = 2.0                 # buy wings at 2 SD away

# Timing windows
ENTRY_TIME_FROM = "15:20:00"
ENTRY_TIME_TO   = "15:30:00"
EXIT_TIME_FROM  = "15:15:00"

# =============================================================================
#  STEP 1  —  LOAD DATA
# =============================================================================

print("=" * 68)
print("  NIFTY 7-DTE SHORT IRON BUTTERFLY  —  BACKTEST")
print("=" * 68)
print(f"\nConnecting to : {DB_PATH}")

conn        = sqlite3.connect(DB_PATH)
summary_raw = pd.read_sql("SELECT * FROM nifty_summary", conn)
chain_raw   = pd.read_sql(
    "SELECT datetime, strike, ce_close, pe_close, DTE FROM nifty_chain", conn
)
conn.close()
print(f"  Summary rows : {len(summary_raw):,}")
print(f"  Chain rows   : {len(chain_raw):,}")

# =============================================================================
#  STEP 2  —  PARSE & PREP
# =============================================================================

def parse_df(df):
    df       = df.copy()
    df["dt"] = pd.to_datetime(df["datetime"], format="%d/%m/%Y %H:%M:%S",
                              errors="coerce")
    df       = df.dropna(subset=["dt"]).sort_values("dt").reset_index(drop=True)
    df["date"] = df["dt"].dt.date
    df["ts"]   = df["dt"].dt.strftime("%H:%M:%S")
    return df

summary = parse_df(summary_raw)
chain   = parse_df(chain_raw)

print(f"\n  Date range : {summary['date'].min()}  to  {summary['date'].max()}")
print(f"  DTE range  : {int(summary['DTE'].min())}  to  {int(summary['DTE'].max())}")

# =============================================================================
#  STEP 3  —  HELPER FUNCTIONS
# =============================================================================

def round_strike(value):
    return round(value / STRIKE_STEP) * STRIKE_STEP


def get_atm_at_entry(entry_date):
    """ATM strike and spot from nifty_summary at ~15:25, DTE=7."""
    rows = summary[
        (summary["date"] == entry_date) &
        (summary["DTE"]  == 7) &
        (summary["ts"]   >= ENTRY_TIME_FROM) &
        (summary["ts"]   <= ENTRY_TIME_TO)
    ].sort_values("ts")
    if rows.empty:
        return None, None
    r = rows.iloc[-1]
    return int(r["future_atm"]), float(r["future_close"])


def get_ce_price(entry_date, strike):
    """CE close at given strike, DTE=7, entry window."""
    rows = chain[
        (chain["date"]   == entry_date) &
        (chain["strike"] == strike) &
        (chain["DTE"]    == 7) &
        (chain["ts"]     >= ENTRY_TIME_FROM) &
        (chain["ts"]     <= ENTRY_TIME_TO)
    ].sort_values("ts")
    if rows.empty:
        return None
    v = rows.iloc[-1]["ce_close"]
    return float(v) if not pd.isna(v) else None


def get_pe_price(entry_date, strike):
    """PE close at given strike, DTE=7, entry window."""
    rows = chain[
        (chain["date"]   == entry_date) &
        (chain["strike"] == strike) &
        (chain["DTE"]    == 7) &
        (chain["ts"]     >= ENTRY_TIME_FROM) &
        (chain["ts"]     <= ENTRY_TIME_TO)
    ].sort_values("ts")
    if rows.empty:
        return None
    v = rows.iloc[-1]["pe_close"]
    return float(v) if not pd.isna(v) else None


def get_eod_spot(check_date):
    """EOD futures settlement from nifty_summary."""
    rows = summary[
        (summary["date"] == check_date) &
        (summary["ts"]   >= EXIT_TIME_FROM)
    ].sort_values("ts")
    if rows.empty:
        return None
    return float(rows.iloc[-1]["future_close"])


def get_trend_move(entry_date):
    """Absolute % move over the 3 sessions before entry."""
    past = (
        summary[
            (summary["date"] < entry_date) &
            (summary["ts"]   >= EXIT_TIME_FROM)
        ]
        .drop_duplicates("date")
        .sort_values("date", ascending=False)
        .head(3)
    )
    if len(past) < 3:
        return None
    s_now = float(past.iloc[0]["future_close"])
    s_old = float(past.iloc[2]["future_close"])
    return abs(s_now - s_old) / s_old

# =============================================================================
#  STEP 4  —  FIND ALL DTE=7 ENTRY DATES
# =============================================================================

entry_dates = sorted(
    summary[
        (summary["DTE"] == 7) &
        (summary["ts"]  >= ENTRY_TIME_FROM)
    ]["date"].unique()
)
print(f"\n  DTE=7 candidate dates : {len(entry_dates)}")

# =============================================================================
#  STEP 5  —  BACKTEST LOOP
# =============================================================================

trades      = []
skip_counts = {}

for entry_date in entry_dates:

    expiry_date = entry_date + timedelta(days=7)

    # ── ATM strike & spot ─────────────────────────────────────────────────────
    atm, entry_spot = get_atm_at_entry(entry_date)
    if atm is None:
        skip_counts["NO_SUMMARY"] = skip_counts.get("NO_SUMMARY", 0) + 1
        continue

    # ── Straddle premium (SELL legs) ──────────────────────────────────────────
    ce_atm = get_ce_price(entry_date, atm)
    pe_atm = get_pe_price(entry_date, atm)
    if ce_atm is None or pe_atm is None:
        skip_counts["NO_ATM_CHAIN"] = skip_counts.get("NO_ATM_CHAIN", 0) + 1
        continue

    straddle = ce_atm + pe_atm

    # ── Coverage % filter ─────────────────────────────────────────────────────
    cov_pct = (straddle / atm) * 100
    if cov_pct < MIN_COV_PCT:
        skip_counts["SKIP_COV_LOW"]  = skip_counts.get("SKIP_COV_LOW",  0) + 1
        continue
    if cov_pct > MAX_COV_PCT:
        skip_counts["SKIP_COV_HIGH"] = skip_counts.get("SKIP_COV_HIGH", 0) + 1
        continue

    # ── Trend filter ──────────────────────────────────────────────────────────
    trend = get_trend_move(entry_date)
    if trend is not None and trend > TREND_FILTER:
        skip_counts["SKIP_TREND"] = skip_counts.get("SKIP_TREND", 0) + 1
        continue

    # ── 2SD wing strikes (BUY legs) ───────────────────────────────────────────
    one_sd       = straddle / 0.7979       # Brenner-Subrahmanyam identity
    two_sd       = SD_MULT * one_sd
    upper_strike = round_strike(atm + two_sd)
    lower_strike = round_strike(atm - two_sd)
    two_sd_dist  = upper_strike - atm     # pts from ATM to each wing

    ce_wing = get_ce_price(entry_date, upper_strike)
    pe_wing = get_pe_price(entry_date, lower_strike)
    if ce_wing is None or pe_wing is None:
        skip_counts["NO_WING_CHAIN"] = skip_counts.get("NO_WING_CHAIN", 0) + 1
        continue

    hedge_cost  = ce_wing + pe_wing

    # ── Net premium after slippage ────────────────────────────────────────────
    net_premium = (straddle * (1 - SLIPPAGE)) - (hedge_cost * (1 + SLIPPAGE))
    if net_premium <= 0:
        skip_counts["NEG_PREMIUM"] = skip_counts.get("NEG_PREMIUM", 0) + 1
        continue

    max_loss_pts = two_sd_dist - net_premium      # worst-case per unit
    max_loss_rs  = max_loss_pts * MAX_LOTS * LOT_SIZE

    # ── Expiry settlement ─────────────────────────────────────────────────────
    exit_spot = get_eod_spot(expiry_date)
    if exit_spot is None:
        skip_counts["NO_EXPIRY"] = skip_counts.get("NO_EXPIRY", 0) + 1
        continue

    # ── P&L ───────────────────────────────────────────────────────────────────
    move_pts       = abs(exit_spot - atm)
    effective_move = min(move_pts, two_sd_dist)
    pnl_pts        = net_premium - effective_move
    pnl_rs         = pnl_pts * MAX_LOTS * LOT_SIZE * (1 - SLIPPAGE)
    win            = pnl_rs > 0
    wing_hit       = move_pts >= two_sd_dist

    trades.append({
        "entry_date"    : entry_date,
        "expiry_date"   : expiry_date,
        "atm"           : atm,
        "entry_spot"    : round(entry_spot,   2),
        "exit_spot"     : round(exit_spot,    2),
        "cov_pct"       : round(cov_pct,      3),
        "ce_atm"        : round(ce_atm,       2),
        "pe_atm"        : round(pe_atm,       2),
        "straddle"      : round(straddle,     2),
        "upper_wing"    : upper_strike,
        "lower_wing"    : lower_strike,
        "ce_wing"       : round(ce_wing,      2),
        "pe_wing"       : round(pe_wing,      2),
        "hedge_cost"    : round(hedge_cost,   2),
        "net_premium"   : round(net_premium,  2),
        "two_sd_dist"   : round(two_sd_dist,  1),
        "move_pts"      : round(move_pts,     2),
        "move_pct"      : round(move_pts / atm * 100, 3),
        "effective_move": round(effective_move, 2),
        "pnl_pts"       : round(pnl_pts,      2),
        "pnl_rs"        : round(pnl_rs,       2),
        "max_loss_rs"   : round(max_loss_rs,  0),
        "wing_hit"      : wing_hit,
        "win"           : win,
    })

results = pd.DataFrame(trades)

# =============================================================================
#  STEP 6  —  FILTER SUMMARY
# =============================================================================

print("\n" + "=" * 68)
print("  FILTER SUMMARY")
print("=" * 68)
print(f"  DTE=7 candidates          : {len(entry_dates)}")
for reason, cnt in skip_counts.items():
    print(f"  {reason:<30} : {cnt}")
print(f"  Traded                    : {len(results)}")

if results.empty:
    print("\n  No trades executed — adjust MIN_COV_PCT / MAX_COV_PCT and rerun.")
    raise SystemExit

# =============================================================================
#  STEP 7  —  PERFORMANCE METRICS
# =============================================================================

results = results.sort_values("entry_date").reset_index(drop=True)
results["cum_pnl"] = results["pnl_rs"].cumsum()

wins     = results[results["win"]]
losses   = results[~results["win"]]
wing_hit = results[results["wing_hit"]]

total_pnl   = results["pnl_rs"].sum()
win_rate    = len(wins) / len(results) * 100
return_pct  = total_pnl / CAPITAL * 100
avg_win     = wins["pnl_rs"].mean()   if len(wins)   else 0
avg_loss    = losses["pnl_rs"].mean() if len(losses) else 0
wl_ratio    = abs(avg_win / avg_loss) if avg_loss != 0 else float("inf")
gross_win   = wins["pnl_rs"].sum()
gross_loss  = abs(losses["pnl_rs"].sum()) if len(losses) else 0
profit_fac  = gross_win / gross_loss if gross_loss > 0 else float("inf")
expectancy  = results["pnl_rs"].mean()

equity  = CAPITAL + results["cum_pnl"]
peak    = equity.cummax()
dd      = (equity - peak) / peak * 100
max_dd  = dd.min()

# ── Sharpe & Sortino ──────────────────────────────────────────────────────────
weekly_ret = results["pnl_rs"] / CAPITAL * 100
sharpe     = (weekly_ret.mean() / weekly_ret.std() * np.sqrt(52)
              if weekly_ret.std() > 0 else 0)
neg_ret    = weekly_ret[weekly_ret < 0]
sortino    = (weekly_ret.mean() / neg_ret.std() * np.sqrt(52)
              if len(neg_ret) > 1 else 0)
recovery   = (total_pnl / abs(results["cum_pnl"].min())
              if results["cum_pnl"].min() < 0 else float("inf"))

# ── Consecutive wins / losses ─────────────────────────────────────────────────
def max_streak(lst, val):
    best = cur = 0
    for v in lst:
        cur = cur + 1 if v == val else 0
        best = max(best, cur)
    return best

max_cw = max_streak(results["win"].tolist(), True)
max_cl = max_streak(results["win"].tolist(), False)

# ── Monthly breakdown ─────────────────────────────────────────────────────────
results["month"] = pd.to_datetime(results["entry_date"]).dt.to_period("M")
monthly = (
    results.groupby("month")
    .agg(trades=("pnl_rs", "count"), pnl=("pnl_rs", "sum"), wins=("win", "sum"))
    .reset_index()
)
monthly["wr"] = monthly["wins"] / monthly["trades"] * 100

# =============================================================================
#  STEP 8  —  PERFORMANCE REPORT
# =============================================================================

S  = "=" * 68
S2 = "-" * 68

print("\n" + S)
print("  CORE METRICS")
print(S)
print(f"  Starting Capital     : Rs {CAPITAL:>12,.0f}")
print(f"  Final Capital        : Rs {CAPITAL + total_pnl:>12,.0f}")
print(f"  Total P&L            : Rs {total_pnl:>+12,.0f}   ({return_pct:+.1f}%)")
print(f"  Total Trades         : {len(results)}")
print(f"  Wins / Losses        : {len(wins)} / {len(losses)}   "
      f"({win_rate:.1f}% win rate)")
print(f"  Profit Factor        : {profit_fac:.2f}")
print(f"  Expectancy / trade   : Rs {expectancy:>+9,.0f}")
print(f"  Max Drawdown         : {max_dd:.1f}%")

print("\n" + S)
print("  RETURN STATISTICS")
print(S)
print(f"  Avg P&L / trade      : Rs {results['pnl_rs'].mean():>+9,.0f}   "
      f"({weekly_ret.mean():.2f}%)")
print(f"  Median P&L           : Rs {results['pnl_rs'].median():>+9,.0f}")
print(f"  Std Dev P&L          : Rs {results['pnl_rs'].std():>9,.0f}")
print(f"  Best trade           : Rs {results['pnl_rs'].max():>+9,.0f}   "
      f"({results['pnl_rs'].max()/CAPITAL*100:.1f}%)")
print(f"  Worst trade          : Rs {results['pnl_rs'].min():>+9,.0f}   "
      f"({results['pnl_rs'].min()/CAPITAL*100:.1f}%)")
print(f"  Avg Win              : Rs {avg_win:>+9,.0f}")
print(f"  Avg Loss             : Rs {avg_loss:>+9,.0f}")
print(f"  Win / Loss ratio     : {wl_ratio:.2f}x")

print("\n" + S)
print("  RISK METRICS")
print(S)
print(f"  Sharpe Ratio (ann.)  : {sharpe:.2f}")
print(f"  Sortino Ratio (ann.) : {sortino:.2f}")
print(f"  Max Consec. Wins     : {max_cw}")
print(f"  Max Consec. Losses   : {max_cl}")
print(f"  Recovery Factor      : {recovery:.2f}")
print(f"  Wing-hit trades      : {len(wing_hit)}  (max-loss trades, "
      f"move > 2SD)")

print("\n" + S)
print("  PREMIUM ANALYTICS")
print(S)
hedge_pct = results["hedge_cost"].mean() / results["straddle"].mean() * 100
prem_kept = results["net_premium"].mean() / results["straddle"].mean() * 100
print(f"  Avg Straddle sold    : {results['straddle'].mean():.1f} pts   "
      f"(Rs {results['straddle'].mean()*LOT_SIZE:,.0f}/lot)")
print(f"  Avg Wing cost        : {results['hedge_cost'].mean():.1f} pts   "
      f"({hedge_pct:.1f}% of straddle)")
print(f"  Avg Net Premium      : {results['net_premium'].mean():.1f} pts   "
      f"({prem_kept:.1f}% retention)")
print(f"  Avg 2SD distance     : {results['two_sd_dist'].mean():.1f} pts")
print(f"  Avg Coverage %       : {results['cov_pct'].mean():.2f}%  "
      f"(range {results['cov_pct'].min():.2f}% - "
      f"{results['cov_pct'].max():.2f}%)")

print("\n" + S)
print("  MOVE ANALYSIS")
print(S)
in_profit  = results[results["win"]]
in_loss_nw = results[~results["win"] & ~results["wing_hit"]]
in_wing    = results[results["wing_hit"]]
up_trades  = len(results[results["exit_spot"] > results["entry_spot"]])
dn_trades  = len(results[results["exit_spot"] < results["entry_spot"]])
print(f"  Avg NIFTY move       : {results['move_pts'].mean():.1f} pts   "
      f"({results['move_pct'].mean():.2f}%)")
print(f"  Median move          : {results['move_pts'].median():.1f} pts")
print(f"  Max move seen        : {results['move_pts'].max():.1f} pts   "
      f"({results['move_pct'].max():.2f}%)")
print(f"  Avg 2SD distance     : {results['two_sd_dist'].mean():.1f} pts")
print(f"  Move / Premium ratio : {results['move_pts'].mean()/results['net_premium'].mean():.2f}x")
print(f"  In profit zone       : {len(in_profit):>3}  ({len(in_profit)/len(results)*100:.1f}%)")
print(f"  Loss (inside wings)  : {len(in_loss_nw):>3}  ({len(in_loss_nw)/len(results)*100:.1f}%)")
print(f"  Wing hit (max loss)  : {len(in_wing):>3}  ({len(in_wing)/len(results)*100:.1f}%)")
print(f"  Direction UP / DN    : {up_trades} / {dn_trades}")

print("\n" + S)
print("  MONTHLY BREAKDOWN")
print(S)
print(f"  {'Month':<10}  {'Trades':>6}  {'P&L Rs':>10}  {'Win%':>6}")
print("  " + S2[:46])
for _, r in monthly.iterrows():
    tag = "  <-- best"  if r["pnl"] == monthly["pnl"].max() else (
          "  <-- worst" if r["pnl"] == monthly["pnl"].min() else "")
    print(f"  {str(r['month']):<10}  {r['trades']:>6}  "
          f"{r['pnl']:>10,.0f}  {r['wr']:>5.0f}%{tag}")
print("  " + S2[:46])
print(f"  {'TOTAL':<10}  {monthly['trades'].sum():>6}  "
      f"{monthly['pnl'].sum():>10,.0f}")

print("\n" + S)
print("  FULL TRADE LOG")
print(S)
hdr = (f"  {'#':>3}  {'Entry':>10}  {'Expiry':>10}  {'ATM':>6}  "
       f"{'Cov%':>5}  {'Sell':>5}  {'Wing':>5}  {'Net':>5}  "
       f"{'2SD':>5}  {'Move':>5}  {'Mv%':>5}  {'P&L Rs':>9}  Result")
print(hdr)
print("  " + S2)
for idx, r in results.iterrows():
    tag = "WIN " if r["win"] else ("MAX " if r["wing_hit"] else "LOSS")
    print(
        f"  {idx+1:>3}  "
        f"{str(r['entry_date']):>10}  "
        f"{str(r['expiry_date']):>10}  "
        f"{r['atm']:>6}  "
        f"{r['cov_pct']:>5.2f}  "
        f"{r['straddle']:>5.0f}  "
        f"{r['hedge_cost']:>5.0f}  "
        f"{r['net_premium']:>5.0f}  "
        f"{r['two_sd_dist']:>5.0f}  "
        f"{r['move_pts']:>5.0f}  "
        f"{r['move_pct']:>5.2f}  "
        f"{r['pnl_rs']:>+9,.0f}  "
        f"{tag}"
    )
print("  " + S2)
print(f"  {'':>57}  {results['pnl_rs'].sum():>+9,.0f}  TOTAL")
print(f"\n  WIN=profit  |  LOSS=within wings  |  MAX=wing struck (max loss)")

# =============================================================================
#  STEP 9  —  PARAMETER SETTINGS RECAP
# =============================================================================

print("\n" + S)
print("  PARAMETER SETTINGS")
print(S)
print(f"  Capital           : Rs {CAPITAL:,.0f}")
print(f"  Lot Size          : {LOT_SIZE}")
print(f"  Max Lots          : {MAX_LOTS}")
print(f"  Slippage          : {SLIPPAGE*100:.1f}%")
print(f"  Min Coverage      : {MIN_COV_PCT:.2f}%  (straddle/ATM*100)")
print(f"  Max Coverage      : {MAX_COV_PCT:.2f}%")
print(f"  Trend Filter      : {TREND_FILTER*100:.1f}%  (3-day move)")
print(f"  Wing Multiplier   : {SD_MULT}x SD")
print(f"  Strike Step       : {STRIKE_STEP}")
print(S)

# =============================================================================
#  STEP 10  —  EQUITY CURVE CHART
# =============================================================================

if HAS_PLOT:
    fig, axes = plt.subplots(2, 1, figsize=(14, 8),
                             gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle("NIFTY 7-DTE Short Iron Butterfly — Backtest",
                 fontsize=14, fontweight="bold")

    # -- Equity curve ----------------------------------------------------------
    ax1 = axes[0]
    eq_plot = pd.concat([pd.Series([CAPITAL]), equity], ignore_index=True)
    ax1.plot(eq_plot.index, eq_plot, color="#2196F3",
             linewidth=2, marker="o", markersize=5, label="Equity")
    ax1.axhline(CAPITAL, color="gray", linestyle="--", linewidth=1,
                label="Starting Capital")
    ax1.fill_between(eq_plot.index, CAPITAL, eq_plot,
                     where=eq_plot >= CAPITAL, alpha=0.15, color="green")
    ax1.fill_between(eq_plot.index, CAPITAL, eq_plot,
                     where=eq_plot <  CAPITAL, alpha=0.15, color="red")
    for i, (_, r) in enumerate(results.iterrows(), start=1):
        ax1.scatter(i, equity.iloc[i-1],
                    color="green" if r["win"] else "red", s=60, zorder=5)
    ax1.set_ylabel("Portfolio Value (Rs)", fontsize=11)
    ax1.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"Rs {x:,.0f}"))
    ax1.set_xticks(range(len(eq_plot)))
    ax1.set_xticklabels(
        ["Start"] + [str(d) for d in results["entry_date"]],
        rotation=45, ha="right", fontsize=7)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_title(
        f"Return: {return_pct:+.1f}%  |  Win Rate: {win_rate:.1f}%  |  "
        f"Max DD: {max_dd:.1f}%  |  Sharpe: {sharpe:.2f}  |  "
        f"Profit Factor: {profit_fac:.2f}",
        fontsize=10)

    # -- Drawdown panel --------------------------------------------------------
    ax2 = axes[1]
    dd_plot = pd.concat([pd.Series([0.0]), dd], ignore_index=True)
    ax2.fill_between(dd_plot.index, 0, dd_plot, color="red", alpha=0.4)
    ax2.plot(dd_plot.index, dd_plot, color="red", linewidth=1)
    ax2.set_ylabel("Drawdown %", fontsize=11)
    ax2.set_xlabel("Trade #", fontsize=11)
    ax2.set_xticks(range(len(dd_plot)))
    ax2.set_xticklabels(
        ["Start"] + list(range(1, len(results)+1)),
        rotation=45, ha="right", fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.set_title("Drawdown", fontsize=10)

    plt.tight_layout()
    plt.savefig("/backtest_equity_curve.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("\n  Chart saved -> /backtest_equity_curve.png")

# =============================================================================
#  STEP 11  —  SAVE CSV
# =============================================================================

out_cols = [
    "entry_date", "expiry_date", "atm", "entry_spot", "exit_spot",
    "cov_pct", "straddle", "ce_atm", "pe_atm",
    "upper_wing", "lower_wing", "ce_wing", "pe_wing",
    "hedge_cost", "net_premium", "two_sd_dist",
    "move_pts", "move_pct", "pnl_pts", "pnl_rs",
    "max_loss_rs", "wing_hit", "win",
]
results[out_cols].to_csv("/backtest_iron_butterfly.csv", index=False)
print("  CSV saved  -> /backtest_iron_butterfly.csv")

