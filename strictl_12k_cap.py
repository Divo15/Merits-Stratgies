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
#  CONFIG
# =============================================================================

DB_PATH = "/content/drive/MyDrive/nifty_chain_next.db"

CAPITAL      = 300_000
LOT_SIZE     = 65
MAX_LOTS     = 1
SLIPPAGE     = 0.005

MIN_COV_PCT  = 1.05
MAX_COV_PCT  = 1.50
TREND_FILTER = 0.015

USE_SKEW_FILTER    = True
MAX_SKEW           = 0.25
USE_IV_JUMP_FILTER = True
MAX_IV_JUMP        = 1.30
USE_HV_IV_FILTER   = True
MAX_HV_IV          = 1.30
HV_WINDOW          = 10
USE_IV_RANK_FILTER = False
IV_RANK_MIN        = 20
IV_RANK_MAX        = 80
IV_RANK_WINDOW     = 26

STRIKE_STEP     = 50
SD_MULT         = 1.25
MAX_LOSS_CAP    = 12_000
MIN_WING_DIST   = 200
MIN_NET_PREMIUM = 50

ENTRY_TIME_FROM = "15:20:00"
ENTRY_TIME_TO   = "15:30:00"
EXIT_TIME_FROM  = "15:15:00"

# =============================================================================
#  LOAD DATA
# =============================================================================

print("=" * 68)
print("  NIFTY 7-DTE SHORT IRON BUTTERFLY  --  BACKTEST")
print("=" * 68)
print(f"\nConnecting to : {DB_PATH}")

conn        = sqlite3.connect(DB_PATH)
summary_raw = pd.read_sql("SELECT * FROM nifty_summary", conn)
chain_raw   = pd.read_sql(
    "SELECT datetime, strike, ce_close, pe_close, DTE FROM nifty_chain", conn)
conn.close()
print(f"  Summary rows : {len(summary_raw):,}")
print(f"  Chain rows   : {len(chain_raw):,}")

# =============================================================================
#  PARSE
# =============================================================================

def parse_df(df):
    df = df.copy()
    df["dt"] = pd.to_datetime(df["datetime"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
    df = df.dropna(subset=["dt"]).sort_values("dt").reset_index(drop=True)
    df["date"] = df["dt"].dt.date
    df["ts"]   = df["dt"].dt.strftime("%H:%M:%S")
    return df

summary = parse_df(summary_raw)
chain   = parse_df(chain_raw)

print(f"\n  Date range : {summary['date'].min()}  to  {summary['date'].max()}")
print(f"  DTE range  : {int(summary['DTE'].min())} to {int(summary['DTE'].max())}  (uses DTE=7 only)")

# =============================================================================
#  HELPERS
# =============================================================================

def round_strike(value):
    return round(value / STRIKE_STEP) * STRIKE_STEP

def get_realized_vol(entry_date, window=10):
    past = (summary[(summary["date"] < entry_date) & (summary["ts"] >= EXIT_TIME_FROM)]
            .drop_duplicates("date").sort_values("date", ascending=False).head(window + 1))
    if len(past) < window:
        return None
    prices = past.sort_values("date")["future_close"].astype(float).values
    return np.diff(np.log(prices)).std() * np.sqrt(252)

def get_atm_at_entry(entry_date):
    rows = summary[(summary["date"] == entry_date) & (summary["DTE"] == 7) &
                   (summary["ts"] >= ENTRY_TIME_FROM) & (summary["ts"] <= ENTRY_TIME_TO)].sort_values("ts")
    if rows.empty:
        return None, None
    r = rows.iloc[-1]
    return int(r["future_atm"]), float(r["future_close"])

def get_ce_price(entry_date, strike):
    rows = chain[(chain["date"] == entry_date) & (chain["strike"] == strike) &
                 (chain["DTE"] == 7) & (chain["ts"] >= ENTRY_TIME_FROM) &
                 (chain["ts"] <= ENTRY_TIME_TO)].sort_values("ts")
    if rows.empty:
        return None
    v = rows.iloc[-1]["ce_close"]
    return float(v) if not pd.isna(v) else None

def get_pe_price(entry_date, strike):
    rows = chain[(chain["date"] == entry_date) & (chain["strike"] == strike) &
                 (chain["DTE"] == 7) & (chain["ts"] >= ENTRY_TIME_FROM) &
                 (chain["ts"] <= ENTRY_TIME_TO)].sort_values("ts")
    if rows.empty:
        return None
    v = rows.iloc[-1]["pe_close"]
    return float(v) if not pd.isna(v) else None

def get_eod_spot(check_date):
    rows = summary[(summary["date"] == check_date) & (summary["ts"] >= EXIT_TIME_FROM)].sort_values("ts")
    if rows.empty:
        return None
    return float(rows.iloc[-1]["future_close"])

def get_trend_move(entry_date):
    past = (summary[(summary["date"] < entry_date) & (summary["ts"] >= EXIT_TIME_FROM)]
            .drop_duplicates("date").sort_values("date", ascending=False).head(3))
    if len(past) < 3:
        return None
    return abs(float(past.iloc[0]["future_close"]) - float(past.iloc[2]["future_close"])) / float(past.iloc[2]["future_close"])

def find_wings(entry_date, atm, straddle):
    start_dist = round_strike(atm + SD_MULT * (straddle / 0.7979)) - atm
    wing_dist  = start_dist
    best       = None
    while wing_dist >= MIN_WING_DIST:
        upper = atm + wing_dist
        lower = atm - wing_dist
        ce_w  = get_ce_price(entry_date, upper)
        pe_w  = get_pe_price(entry_date, lower)
        if ce_w is None or pe_w is None:
            wing_dist -= STRIKE_STEP; continue
        hc       = ce_w + pe_w
        net_prem = (straddle * (1 - SLIPPAGE)) - (hc * (1 + SLIPPAGE))
        if net_prem < MIN_NET_PREMIUM:
            wing_dist -= STRIKE_STEP; continue
        ml_pts = wing_dist - net_prem
        ml_rs  = ml_pts * MAX_LOTS * LOT_SIZE
        candidate = dict(upper=upper, lower=lower, ce_wing=ce_w, pe_wing=pe_w,
                         hedge_cost=hc, net_premium=net_prem, wing_dist=wing_dist,
                         max_loss_pts=ml_pts, max_loss_rs=ml_rs,
                         cap_hit=(ml_rs > MAX_LOSS_CAP))
        if best is None or ml_rs < best["max_loss_rs"]:
            best = candidate
        if ml_rs <= MAX_LOSS_CAP:
            return best
        wing_dist -= STRIKE_STEP
    return best

# =============================================================================
#  ENTRY DATES & COV HISTORY
# =============================================================================

entry_dates = sorted(
    summary[(summary["DTE"] == 7) & (summary["ts"] >= ENTRY_TIME_FROM)]["date"].unique())
print(f"\n  DTE=7 candidate dates : {len(entry_dates)}")

print("  Pre-computing coverage history...", end=" ")
cov_history = {}
for _d in entry_dates:
    _atm, _ = get_atm_at_entry(_d)
    if _atm is None: continue
    _ce = get_ce_price(_d, _atm)
    _pe = get_pe_price(_d, _atm)
    if _ce is not None and _pe is not None:
        cov_history[_d] = (_ce + _pe) / _atm * 100
print(f"done  ({len(cov_history)} data points)")

def get_iv_rank(entry_date, current_cov, window=IV_RANK_WINDOW):
    past = sorted([v for d, v in cov_history.items() if d < entry_date])[-window:]
    if len(past) < 5: return 50
    lo, hi = min(past), max(past)
    if hi == lo: return 50
    return (current_cov - lo) / (hi - lo) * 100

# =============================================================================
#  BACKTEST LOOP
# =============================================================================

trades            = []
skip_counts       = {}
prev_straddle_cov = None

for entry_date in entry_dates:
    expiry_date = entry_date + timedelta(days=7)

    atm, entry_spot = get_atm_at_entry(entry_date)
    if atm is None:
        skip_counts["NO_SUMMARY"] = skip_counts.get("NO_SUMMARY", 0) + 1; continue

    ce_atm = get_ce_price(entry_date, atm)
    pe_atm = get_pe_price(entry_date, atm)
    if ce_atm is None or pe_atm is None:
        skip_counts["NO_ATM_CHAIN"] = skip_counts.get("NO_ATM_CHAIN", 0) + 1; continue

    straddle = ce_atm + pe_atm
    cov_pct  = (straddle / atm) * 100

    if cov_pct < MIN_COV_PCT:
        skip_counts["SKIP_COV_LOW"] = skip_counts.get("SKIP_COV_LOW", 0) + 1
        prev_straddle_cov = cov_pct; continue
    if cov_pct > MAX_COV_PCT:
        skip_counts["SKIP_COV_HIGH"] = skip_counts.get("SKIP_COV_HIGH", 0) + 1
        prev_straddle_cov = cov_pct; continue

    trend = get_trend_move(entry_date)
    if trend is not None and trend > TREND_FILTER:
        skip_counts["SKIP_TREND"] = skip_counts.get("SKIP_TREND", 0) + 1
        prev_straddle_cov = cov_pct; continue

    skew_ratio = abs(ce_atm - pe_atm) / straddle
    if USE_SKEW_FILTER and skew_ratio > MAX_SKEW:
        skip_counts["SKIP_SKEW"] = skip_counts.get("SKIP_SKEW", 0) + 1
        prev_straddle_cov = cov_pct; continue

    if USE_IV_JUMP_FILTER and prev_straddle_cov is not None:
        iv_jump = cov_pct / prev_straddle_cov
        if iv_jump > MAX_IV_JUMP:
            skip_counts["SKIP_IV_JUMP"] = skip_counts.get("SKIP_IV_JUMP", 0) + 1
            prev_straddle_cov = cov_pct; continue
    else:
        iv_jump = 1.0

    realized_vol = get_realized_vol(entry_date, HV_WINDOW)
    implied_vol  = (straddle / atm) / 0.7979 * np.sqrt(52)
    hv_iv        = (realized_vol / implied_vol) if realized_vol else 0.0
    if USE_HV_IV_FILTER and realized_vol is not None and hv_iv > MAX_HV_IV:
        skip_counts["SKIP_HV_IV"] = skip_counts.get("SKIP_HV_IV", 0) + 1
        prev_straddle_cov = cov_pct; continue

    iv_rank = get_iv_rank(entry_date, cov_pct)
    if USE_IV_RANK_FILTER and (iv_rank < IV_RANK_MIN or iv_rank > IV_RANK_MAX):
        skip_counts["SKIP_IV_RANK"] = skip_counts.get("SKIP_IV_RANK", 0) + 1
        prev_straddle_cov = cov_pct; continue

    prev_straddle_cov = cov_pct

    wing = find_wings(entry_date, atm, straddle)
    if wing is None:
        skip_counts["NO_WING_CHAIN"] = skip_counts.get("NO_WING_CHAIN", 0) + 1; continue

    upper_strike = wing["upper"]
    lower_strike = wing["lower"]
    ce_wing      = wing["ce_wing"]
    pe_wing      = wing["pe_wing"]
    hedge_cost   = wing["hedge_cost"]
    net_premium  = wing["net_premium"]
    two_sd_dist  = wing["wing_dist"]
    max_loss_pts = wing["max_loss_pts"]
    max_loss_rs  = wing["max_loss_rs"]
    cap_hit      = wing["cap_hit"]

    exit_spot = get_eod_spot(expiry_date)
    if exit_spot is None:
        skip_counts["NO_EXPIRY"] = skip_counts.get("NO_EXPIRY", 0) + 1; continue

    move_pts       = abs(exit_spot - atm)
    effective_move = min(move_pts, two_sd_dist)
    pnl_pts        = net_premium - effective_move
    pnl_rs         = pnl_pts * MAX_LOTS * LOT_SIZE * (1 - SLIPPAGE)
    win            = pnl_rs > 0
    wing_hit       = move_pts >= two_sd_dist

    trades.append({
        "entry_date": entry_date, "expiry_date": expiry_date, "atm": atm,
        "entry_spot": round(entry_spot, 2), "exit_spot": round(exit_spot, 2),
        "cov_pct": round(cov_pct, 3), "ce_atm": round(ce_atm, 2), "pe_atm": round(pe_atm, 2),
        "straddle": round(straddle, 2), "upper_wing": upper_strike, "lower_wing": lower_strike,
        "ce_wing": round(ce_wing, 2), "pe_wing": round(pe_wing, 2),
        "hedge_cost": round(hedge_cost, 2), "net_premium": round(net_premium, 2),
        "two_sd_dist": two_sd_dist, "max_loss_pts": round(max_loss_pts, 2),
        "max_loss_rs": round(max_loss_rs, 0), "cap_hit": cap_hit,
        "move_pts": round(move_pts, 2), "move_pct": round(move_pts / atm * 100, 3),
        "effective_move": round(effective_move, 2), "pnl_pts": round(pnl_pts, 2),
        "pnl_rs": round(pnl_rs, 2), "wing_hit": wing_hit, "win": win,
        "skew_ratio": round(skew_ratio, 3), "iv_jump": round(iv_jump, 3),
        "hv_iv": round(hv_iv, 3), "iv_rank": round(iv_rank, 1),
    })

results = pd.DataFrame(trades)

# =============================================================================
#  FILTER SUMMARY
# =============================================================================

print("\n" + "=" * 68)
print("  FILTER SUMMARY")
print("=" * 68)
print(f"  DTE=7 candidates : {len(entry_dates)}")
for reason, cnt in skip_counts.items():
    print(f"  {reason:<30} : {cnt}")
print(f"  Traded           : {len(results)}")

if results.empty:
    print("\n  No trades -- adjust filters and rerun.")
    raise SystemExit

# =============================================================================
#  METRICS
# =============================================================================

results = results.sort_values("entry_date").reset_index(drop=True)
results["cum_pnl"] = results["pnl_rs"].cumsum()

wins        = results[results["win"]]
losses      = results[~results["win"]]
wing_hit_df = results[results["wing_hit"]]
cap_exc     = results[results["cap_hit"]]

total_pnl  = results["pnl_rs"].sum()
win_rate   = len(wins) / len(results) * 100
return_pct = total_pnl / CAPITAL * 100
avg_win    = wins["pnl_rs"].mean()   if len(wins)   else 0
avg_loss   = losses["pnl_rs"].mean() if len(losses) else 0
wl_ratio   = abs(avg_win / avg_loss) if avg_loss != 0 else float("inf")
profit_fac = wins["pnl_rs"].sum() / abs(losses["pnl_rs"].sum()) if len(losses) else float("inf")
expectancy = results["pnl_rs"].mean()
equity     = CAPITAL + results["cum_pnl"]
peak       = equity.cummax()
dd         = (equity - peak) / peak * 100
max_dd     = dd.min()
weekly_ret = results["pnl_rs"] / CAPITAL * 100
sharpe     = weekly_ret.mean() / weekly_ret.std() * np.sqrt(52) if weekly_ret.std() > 0 else 0
neg_ret    = weekly_ret[weekly_ret < 0]
sortino    = weekly_ret.mean() / neg_ret.std() * np.sqrt(52) if len(neg_ret) > 1 else 0
recovery   = total_pnl / abs(results["cum_pnl"].min()) if results["cum_pnl"].min() < 0 else float("inf")

def max_streak(lst, val):
    best = cur = 0
    for v in lst:
        cur = cur + 1 if v == val else 0
        best = max(best, cur)
    return best

max_cw = max_streak(results["win"].tolist(), True)
max_cl = max_streak(results["win"].tolist(), False)

results["month"] = pd.to_datetime(results["entry_date"]).dt.to_period("M")
monthly = (results.groupby("month")
           .agg(trades=("pnl_rs","count"), pnl=("pnl_rs","sum"), wins=("win","sum"))
           .reset_index())
monthly["wr"] = monthly["wins"] / monthly["trades"] * 100

# =============================================================================
#  REPORT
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
print(f"  Wins / Losses        : {len(wins)} / {len(losses)}   ({win_rate:.1f}% win rate)")
print(f"  Profit Factor        : {profit_fac:.2f}")
print(f"  Expectancy / trade   : Rs {expectancy:>+9,.0f}")
print(f"  Max Drawdown         : {max_dd:.1f}%")

print("\n" + S)
print("  RETURN STATISTICS")
print(S)
print(f"  Avg P&L / trade      : Rs {results['pnl_rs'].mean():>+9,.0f}   ({weekly_ret.mean():.2f}%)")
print(f"  Median P&L           : Rs {results['pnl_rs'].median():>+9,.0f}")
print(f"  Best trade           : Rs {results['pnl_rs'].max():>+9,.0f}   ({results['pnl_rs'].max()/CAPITAL*100:.1f}%)")
print(f"  Worst trade          : Rs {results['pnl_rs'].min():>+9,.0f}   ({results['pnl_rs'].min()/CAPITAL*100:.1f}%)")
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
print(f"  Wing-hit trades      : {len(wing_hit_df)}")
print(f"  Cap exceeded         : {len(cap_exc)}  (tightest wing still above Rs {MAX_LOSS_CAP:,})")
print(f"  Max Loss seen        : Rs {results['max_loss_rs'].max():>9,.0f}")
print(f"  Avg Max Loss         : Rs {results['max_loss_rs'].mean():>9,.0f}")

print("\n" + S)
print("  PREMIUM ANALYTICS")
print(S)
hedge_pct = results["hedge_cost"].mean() / results["straddle"].mean() * 100
prem_kept = results["net_premium"].mean() / results["straddle"].mean() * 100
print(f"  Avg Straddle sold    : {results['straddle'].mean():.1f} pts   (Rs {results['straddle'].mean()*LOT_SIZE:,.0f}/lot)")
print(f"  Avg Wing cost        : {results['hedge_cost'].mean():.1f} pts   ({hedge_pct:.1f}% of straddle)")
print(f"  Avg Net Premium      : {results['net_premium'].mean():.1f} pts   ({prem_kept:.1f}% retention)")
print(f"  Avg Wing Distance    : {results['two_sd_dist'].mean():.1f} pts")
print(f"  Avg Coverage pct     : {results['cov_pct'].mean():.2f}%")

print("\n" + S)
print("  MONTHLY BREAKDOWN")
print(S)
print(f"  {'Month':<10}  {'Trades':>6}  {'P&L Rs':>10}  {'Win%':>6}")
print("  " + S2[:46])
for _, r in monthly.iterrows():
    tag = "  <-- best"  if r["pnl"] == monthly["pnl"].max() else (
          "  <-- worst" if r["pnl"] == monthly["pnl"].min() else "")
    print(f"  {str(r['month']):<10}  {r['trades']:>6}  {r['pnl']:>10,.0f}  {r['wr']:>5.0f}%{tag}")
print("  " + S2[:46])
print(f"  {'TOTAL':<10}  {monthly['trades'].sum():>6}  {monthly['pnl'].sum():>10,.0f}")

print("\n" + S)
print("  FULL TRADE LOG")
print(S)
print(f"  {'#':>3}  {'Entry':>10}  {'ATM':>6}  {'Cov%':>5}  "
      f"{'BuyCE':>6}  {'BuyPE':>6}  {'Net':>5}  {'WDist':>5}  "
      f"{'MaxLoss':>8}  {'Move':>5}  {'P&L Rs':>9}  Result")
print("  " + S2)
for idx, r in results.iterrows():
    tag  = "WIN " if r["win"] else ("MAX " if r["wing_hit"] else "LOSS")
    flag = "!" if r["cap_hit"] else " "
    print(f"  {idx+1:>3}  {str(r['entry_date']):>10}  {r['atm']:>6}  {r['cov_pct']:>5.2f}  "
          f"{r['upper_wing']:>6}  {r['lower_wing']:>6}  {r['net_premium']:>5.0f}  "
          f"{r['two_sd_dist']:>5.0f}  {r['max_loss_rs']:>8,.0f}  "
          f"{r['move_pts']:>5.0f}  {r['pnl_rs']:>+9,.0f}  {tag}{flag}")
print("  " + S2)
print(f"  {'':>71}  {results['pnl_rs'].sum():>+9,.0f}  TOTAL")
print(f"\n  WIN=profit  LOSS=within wings  MAX=wing struck  !=cap exceeded")

print("\n" + S)
print("  PARAMETER SETTINGS")
print(S)
print(f"  Capital        : Rs {CAPITAL:,.0f}")
print(f"  Lot Size       : {LOT_SIZE}  |  Max Lots : {MAX_LOTS}  |  Slippage : {SLIPPAGE*100:.1f}%")
print(f"  Coverage       : {MIN_COV_PCT}% to {MAX_COV_PCT}%")
print(f"  Trend Filter   : {TREND_FILTER*100:.1f}%  (3-day move)")
print(f"  Skew Filter    : {'ON  max=' + str(MAX_SKEW) if USE_SKEW_FILTER else 'OFF'}")
print(f"  IV Jump Filter : {'ON  max=' + str(MAX_IV_JUMP) + 'x' if USE_IV_JUMP_FILTER else 'OFF'}")
print(f"  HV/IV Filter   : {'ON  max=' + str(MAX_HV_IV) + 'x' if USE_HV_IV_FILTER else 'OFF'}")
print(f"  IV Rank Filter : {'ON  ' + str(IV_RANK_MIN) + '-' + str(IV_RANK_MAX) if USE_IV_RANK_FILTER else 'OFF'}")
print(f"  Wing Start     : {SD_MULT}x SD  (tightened dynamically)")
print(f"  Max Loss Cap   : Rs {MAX_LOSS_CAP:,}  (hard cap per trade)")
print(f"  Min Wing Dist  : {MIN_WING_DIST} pts")
print(S)

# =============================================================================
#  EQUITY CURVE
# =============================================================================

if HAS_PLOT:
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle("NIFTY 7-DTE Short Iron Butterfly -- Backtest  (Dynamic Wings, Max Loss Cap Rs 12K)",
                 fontsize=13, fontweight="bold")
    ax1 = axes[0]
    eq_plot = pd.concat([pd.Series([CAPITAL]), equity], ignore_index=True)
    ax1.plot(eq_plot.index, eq_plot, color="#2196F3", linewidth=2, marker="o", markersize=5, label="Equity")
    ax1.axhline(CAPITAL, color="gray", linestyle="--", linewidth=1, label="Starting Capital")
    ax1.fill_between(eq_plot.index, CAPITAL, eq_plot, where=eq_plot >= CAPITAL, alpha=0.15, color="green")
    ax1.fill_between(eq_plot.index, CAPITAL, eq_plot, where=eq_plot <  CAPITAL, alpha=0.15, color="red")
    for i, (_, r) in enumerate(results.iterrows(), start=1):
        ax1.scatter(i, equity.iloc[i-1], color="green" if r["win"] else "red", s=60, zorder=5)
    ax1.set_ylabel("Portfolio Value (Rs)", fontsize=11)
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"Rs {x:,.0f}"))
    ax1.set_xticks(range(len(eq_plot)))
    ax1.set_xticklabels(["Start"] + [str(d) for d in results["entry_date"]], rotation=45, ha="right", fontsize=7)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_title(f"Return: {return_pct:+.1f}%  |  Win Rate: {win_rate:.1f}%  |  "
                  f"Max DD: {max_dd:.1f}%  |  Sharpe: {sharpe:.2f}  |  "
                  f"Profit Factor: {profit_fac:.2f}  |  Max Loss Cap: Rs {MAX_LOSS_CAP:,}", fontsize=10)
    ax2 = axes[1]
    dd_plot = pd.concat([pd.Series([0.0]), dd], ignore_index=True)
    ax2.fill_between(dd_plot.index, 0, dd_plot, color="red", alpha=0.4)
    ax2.plot(dd_plot.index, dd_plot, color="red", linewidth=1)
    ax2.set_ylabel("Drawdown %", fontsize=11)
    ax2.set_xlabel("Trade #", fontsize=11)
    ax2.set_xticks(range(len(dd_plot)))
    ax2.set_xticklabels(["Start"] + list(range(1, len(results)+1)), rotation=45, ha="right", fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.set_title("Drawdown", fontsize=10)
    plt.tight_layout()
    plt.savefig("/content/backtest_equity_curve.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("\n  Chart saved -> /content/backtest_equity_curve.png")

# =============================================================================
#  SAVE CSV
# =============================================================================

out_cols = [
    "entry_date", "expiry_date", "atm", "entry_spot", "exit_spot",
    "cov_pct", "skew_ratio", "iv_jump", "hv_iv", "iv_rank",
    "straddle", "ce_atm", "pe_atm", "upper_wing", "lower_wing",
    "ce_wing", "pe_wing", "hedge_cost", "net_premium", "two_sd_dist",
    "move_pts", "move_pct", "pnl_pts", "pnl_rs",
    "max_loss_rs", "cap_hit", "wing_hit", "win",
]
results[out_cols].to_csv("/content/backtest_iron_butterfly.csv", index=False)
print("  CSV saved  -> /content/backtest_iron_butterfly.csv")
