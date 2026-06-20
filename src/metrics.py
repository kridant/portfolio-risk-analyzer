import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import os

os.makedirs("outputs", exist_ok=True)

# ── 1. Load the data we saved in M1
returns  = pd.read_csv("outputs/returns.csv", index_col=0, parse_dates=True)
weights  = np.array([0.50, 0.30, 0.20])
portfolio_returns = returns.dot(weights).squeeze()

TRADING_DAYS = 252      # number of trading days in a year
RISK_FREE     = 0.07    # 7% — typical Indian FD / govt bond rate
CONFIDENCE    = 0.95    # 95% confidence for VaR

# ── 2. VaR — three methods

# Method 1: Historical VaR
# Sort all past returns, take the 5th percentile directly
historical_var = np.percentile(portfolio_returns, (1 - CONFIDENCE) * 100)

# Method 2: Parametric VaR
# Assume returns follow a normal distribution
# Use mean and std to calculate the 5th percentile mathematically
mu    = portfolio_returns.mean()
sigma = portfolio_returns.std()
parametric_var = stats.norm.ppf(1 - CONFIDENCE, mu, sigma)

# Method 3: CVaR (Conditional VaR / Expected Shortfall)
# Average of all days that were WORSE than the historical VaR
cvar = portfolio_returns[portfolio_returns <= historical_var].mean()

# ── 3. Sharpe Ratio 
daily_risk_free   = RISK_FREE / TRADING_DAYS
excess_returns    = portfolio_returns - daily_risk_free
sharpe_ratio      = (excess_returns.mean() / excess_returns.std()) * np.sqrt(TRADING_DAYS)

# ── 4. Max Drawdo
cumulative        = (1 + portfolio_returns).cumprod()
rolling_max       = cumulative.cummax()
drawdown          = (cumulative - rolling_max) / rolling_max
max_drawdown      = drawdown.min()

# ── 5. Annualised return and volatility ───────────────────────────────
annual_return     = portfolio_returns.mean() * TRADING_DAYS
annual_volatility = portfolio_returns.std()  * np.sqrt(TRADING_DAYS)

# ── 6. Print the risk report ──────────────────────────────────────────
print("=" * 45)
print("       PORTFOLIO RISK REPORT")
print("=" * 45)
print(f"\n  Annualised Return     : {annual_return*100:.2f}%")
print(f"  Annualised Volatility : {annual_volatility*100:.2f}%")
print(f"\n  VaR 95% (Historical)  : {historical_var*100:.2f}%")
print(f"  VaR 95% (Parametric)  : {parametric_var*100:.2f}%")
print(f"  CVaR 95%              : {cvar*100:.2f}%")
print(f"\n  Sharpe Ratio          : {sharpe_ratio:.2f}")
print(f"  Max Drawdown          : {max_drawdown*100:.2f}%")
print("=" * 45)
print("\n  How to read this:")
print(f"  On 95% of days, loss ≤ {abs(historical_var)*100:.2f}%")
print(f"  On the worst 5% of days, avg loss = {abs(cvar)*100:.2f}%")
if sharpe_ratio > 1:
    print(f"  Sharpe {sharpe_ratio:.2f} → good risk-adjusted return")
else:
    print(f"  Sharpe {sharpe_ratio:.2f} → consider rebalancing weights")

# ── 7. Save report to file ────────────────────────────────────────────
with open("outputs/risk_report.txt", "w") as f:
    f.write(f"Annual Return     : {annual_return*100:.2f}%\n")
    f.write(f"Annual Volatility : {annual_volatility*100:.2f}%\n")
    f.write(f"VaR 95% Hist      : {historical_var*100:.2f}%\n")
    f.write(f"VaR 95% Param     : {parametric_var*100:.2f}%\n")
    f.write(f"CVaR 95%          : {cvar*100:.2f}%\n")
    f.write(f"Sharpe Ratio      : {sharpe_ratio:.2f}\n")
    f.write(f"Max Drawdown      : {max_drawdown*100:.2f}%\n")

# ── 8. Plot — drawdown over time ──────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(12, 8))

# Chart 1 — cumulative portfolio growth
cumulative.plot(ax=axes[0], color="steelblue",
                title="Cumulative Portfolio Growth")
axes[0].set_ylabel("Portfolio Value (₹1 invested)")
axes[0].axhline(1, color="gray", linewidth=0.8, linestyle="--")

# Chart 2 — drawdown over time
drawdown.plot(ax=axes[1], color="red", alpha=0.7,
              title="Drawdown Over Time")
axes[1].fill_between(drawdown.index, drawdown, 0, alpha=0.3, color="red")
axes[1].set_ylabel("Drawdown %")
axes[1].axhline(max_drawdown, color="darkred", linewidth=1,
                linestyle="--", label=f"Max drawdown: {max_drawdown*100:.1f}%")
axes[1].legend()

plt.tight_layout()
plt.savefig("outputs/02_risk_metrics.png", dpi=150)
plt.show()
print("\nChart saved to outputs/02_risk_metrics.png")