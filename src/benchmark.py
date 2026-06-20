import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
import os

os.makedirs("outputs", exist_ok=True)

# ── 1. Load portfolio data from M1 ────────────────────────────────────
returns = pd.read_csv("outputs/returns.csv", index_col=0, parse_dates=True)
weights = np.array([0.50, 0.30, 0.20])
portfolio_returns = returns.dot(weights).squeeze()

# ── 2. Download Nifty 50 as benchmark ────────────────────────────────
print("Downloading Nifty 50 data...")
nifty_raw    = yf.download("^NSEI", start="2019-01-01",
                            end="2024-01-01", auto_adjust=True)
nifty_prices = nifty_raw["Close"].squeeze()
nifty_returns = nifty_prices.pct_change().dropna().squeeze()

# ── 3. Align dates — both series must have same dates ─────────────────
# Some days portfolio traded but Nifty didn't or vice versa
# inner join keeps only dates that exist in BOTH
combined = pd.DataFrame({
    "Portfolio" : portfolio_returns,
    "Nifty 50"  : nifty_returns
}).dropna()

portfolio_returns = combined["Portfolio"]
nifty_returns     = combined["Nifty 50"]

# ── 4. Cumulative returns ─────────────────────────────────────────────
portfolio_cumulative = (1 + portfolio_returns).cumprod()
nifty_cumulative     = (1 + nifty_returns).cumprod()

# ── 5. Performance metrics for both ──────────────────────────────────
TRADING_DAYS = 252
RISK_FREE     = 0.07

def get_metrics(ret):
    annual_return = ret.mean() * TRADING_DAYS
    annual_vol    = ret.std()  * np.sqrt(TRADING_DAYS)
    sharpe        = (ret.mean() - RISK_FREE/TRADING_DAYS) / ret.std() * np.sqrt(TRADING_DAYS)
    cumulative    = (1 + ret).cumprod()
    rolling_max   = cumulative.cummax()
    max_dd        = ((cumulative - rolling_max) / rolling_max).min()
    return {
        "Annual Return"    : f"{annual_return*100:.2f}%",
        "Annual Volatility": f"{annual_vol*100:.2f}%",
        "Sharpe Ratio"     : f"{sharpe:.2f}",
        "Max Drawdown"     : f"{max_dd*100:.2f}%"
    }

port_metrics  = get_metrics(portfolio_returns)
nifty_metrics = get_metrics(nifty_returns)

# ── 6. Print comparison table ─────────────────────────────────────────
print("\n" + "=" * 50)
print("        PORTFOLIO vs NIFTY 50 COMPARISON")
print("=" * 50)
print(f"{'Metric':<22} {'Portfolio':>12} {'Nifty 50':>12}")
print("-" * 50)
for key in port_metrics:
    print(f"{key:<22} {port_metrics[key]:>12} {nifty_metrics[key]:>12}")
print("=" * 50)

total_port  = portfolio_cumulative.iloc[-1]
total_nifty = nifty_cumulative.iloc[-1]
print(f"\n  ₹100 invested in 2019 became:")
print(f"  Your portfolio : ₹{total_port*100:.2f}")
print(f"  Nifty 50       : ₹{total_nifty*100:.2f}")

if total_port > total_nifty:
    print(f"\n  ✓ You BEAT the market by {(total_port-total_nifty)*100:.2f}%")
else:
    print(f"\n  ✗ Market beat you by {(total_nifty-total_port)*100:.2f}%")

# ── 7. Plot ───────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(12, 10))

# Chart 1 — cumulative growth comparison
portfolio_cumulative.plot(ax=axes[0], color="steelblue",
                          linewidth=2, label="My Portfolio")
nifty_cumulative.plot(ax=axes[0],    color="orange",
                      linewidth=2, label="Nifty 50")
axes[0].set_title("Portfolio vs Nifty 50 — Cumulative Growth (2019–2024)")
axes[0].set_ylabel("Growth of ₹1 invested")
axes[0].axhline(1, color="gray", linewidth=0.8, linestyle="--")
axes[0].legend()
axes[0].fill_between(portfolio_cumulative.index,
                     portfolio_cumulative,
                     nifty_cumulative,
                     where=portfolio_cumulative >= nifty_cumulative,
                     alpha=0.15, color="green",
                     label="Portfolio ahead")
axes[0].fill_between(portfolio_cumulative.index,
                     portfolio_cumulative,
                     nifty_cumulative,
                     where=portfolio_cumulative < nifty_cumulative,
                     alpha=0.15, color="red",
                     label="Nifty ahead")

# Chart 2 — rolling 30-day return comparison
roll_port  = portfolio_returns.rolling(30).mean() * TRADING_DAYS
roll_nifty = nifty_returns.rolling(30).mean()     * TRADING_DAYS
roll_port.plot(ax=axes[1],  color="steelblue",
               linewidth=1.5, label="Portfolio (30d rolling)")
roll_nifty.plot(ax=axes[1], color="orange",
                linewidth=1.5, label="Nifty 50 (30d rolling)")
axes[1].axhline(0, color="gray", linewidth=0.8, linestyle="--")
axes[1].set_title("Rolling 30-Day Annualised Return")
axes[1].set_ylabel("Annualised Return")
axes[1].legend()

plt.tight_layout()
plt.savefig("outputs/04_benchmark.png", dpi=150)
plt.show()
print("\nChart saved to outputs/04_benchmark.png")