import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import json
import os

os.makedirs("outputs", exist_ok=True)

# ── 1. Load data ───────────────────────────────────────────────────────
returns = pd.read_csv("outputs/returns.csv", index_col=0, parse_dates=True)
TICKERS      = list(returns.columns)
TRADING_DAYS = 252
RISK_FREE     = 0.07

# ── 2. Calculate mean returns and covariance matrix ───────────────────
mean_returns = returns.mean()          # average daily return per stock
cov_matrix   = returns.cov()           # how stocks move together

print("Mean daily returns:")
print(mean_returns)
print("\nCovariance matrix:")
print(cov_matrix)

# ── 3. Generate random portfolios ─────────────────────────────────────
NUM_PORTFOLIOS = 10000

port_returns  = []
port_vols     = []
port_sharpes  = []
port_weights  = []

for _ in range(NUM_PORTFOLIOS):
    # Generate random weights that sum to 1
    w = np.random.random(len(TICKERS))
    w = w / w.sum()                    # divide by sum → always sums to 1

    # Portfolio return = weighted average of stock returns
    p_return = np.dot(w, mean_returns) * TRADING_DAYS

    # Portfolio volatility = from covariance matrix
    p_vol = np.sqrt(np.dot(w.T, np.dot(cov_matrix, w))) * np.sqrt(TRADING_DAYS)

    # Sharpe ratio
    p_sharpe = (p_return - RISK_FREE) / p_vol

    port_returns.append(p_return)
    port_vols.append(p_vol)
    port_sharpes.append(p_sharpe)
    port_weights.append(w)

port_returns  = np.array(port_returns)
port_vols     = np.array(port_vols)
port_sharpes  = np.array(port_sharpes)
port_weights  = np.array(port_weights)

# ── 4. Find the optimal portfolio (Maximum Sharpe Ratio) ──────────────
# scipy minimize finds the MINIMUM of a function
# To find MAXIMUM Sharpe, we minimize NEGATIVE Sharpe

def negative_sharpe(weights):
    w         = np.array(weights)
    p_return  = np.dot(w, mean_returns) * TRADING_DAYS
    p_vol     = np.sqrt(np.dot(w.T, np.dot(cov_matrix, w))) * np.sqrt(TRADING_DAYS)
    return -(p_return - RISK_FREE) / p_vol    # negative because we minimize

# Constraints — weights must sum to 1
constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1}

# Bounds — each weight between 0 and 1 (no short selling)
bounds = tuple((0, 1) for _ in TICKERS)

# Starting guess — equal weights
initial_weights = np.array([1/len(TICKERS)] * len(TICKERS))

# Run the optimizer
result = minimize(negative_sharpe,
                  initial_weights,
                  method="SLSQP",
                  bounds=bounds,
                  constraints=constraints)

optimal_weights = result.x

# Calculate metrics for optimal portfolio
opt_return = np.dot(optimal_weights, mean_returns) * TRADING_DAYS
opt_vol    = np.sqrt(np.dot(optimal_weights.T,
             np.dot(cov_matrix, optimal_weights))) * np.sqrt(TRADING_DAYS)
opt_sharpe = (opt_return - RISK_FREE) / opt_vol

# ── 5. Print results ──────────────────────────────────────────────────
print("\n" + "=" * 45)
print("     EFFICIENT FRONTIER RESULTS")
print("=" * 45)
print("\n  Optimal Portfolio Weights:")
for ticker, weight in zip(TICKERS, optimal_weights):
    print(f"  {ticker:<15} : {weight*100:.2f}%")
print(f"\n  Expected Annual Return : {opt_return*100:.2f}%")
print(f"  Expected Volatility    : {opt_vol*100:.2f}%")
print(f"  Sharpe Ratio           : {opt_sharpe:.2f}")
print("=" * 45)
print("\n  Your original weights vs optimal:")
original = np.array([0.50, 0.30, 0.20])
orig_ret = np.dot(original, mean_returns) * TRADING_DAYS
orig_vol = np.sqrt(np.dot(original.T,
           np.dot(cov_matrix, original))) * np.sqrt(TRADING_DAYS)
orig_sharpe = (orig_ret - RISK_FREE) / orig_vol
print(f"  {'':15}   {'Return':>8} {'Vol':>8} {'Sharpe':>8}")
print(f"  {'Original':15} : {orig_ret*100:>7.2f}% {orig_vol*100:>7.2f}% {orig_sharpe:>8.2f}")
print(f"  {'Optimal':15} : {opt_return*100:>7.2f}% {opt_vol*100:>7.2f}% {opt_sharpe:>8.2f}")

# ── 6. Save optimal weights ───────────────────────────────────────────
optimal_dict = {ticker: round(float(w), 4)
                for ticker, w in zip(TICKERS, optimal_weights)}
with open("outputs/optimal_weights.json", "w") as f:
    json.dump(optimal_dict, f, indent=2)
print("\n  Optimal weights saved to outputs/optimal_weights.json")

# ── 7. Plot — Efficient Frontier ──────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 7))

# Scatter plot — all 10,000 random portfolios
# Color each dot by its Sharpe ratio
scatter = ax.scatter(port_vols * 100,
                     port_returns * 100,
                     c=port_sharpes,
                     cmap="viridis",
                     alpha=0.4,
                     s=8)
plt.colorbar(scatter, label="Sharpe Ratio")

# Mark the optimal portfolio (max Sharpe)
ax.scatter(opt_vol * 100, opt_return * 100,
           color="red", s=200, zorder=5,
           marker="*", label=f"Optimal (Sharpe={opt_sharpe:.2f})")

# Mark your original portfolio
ax.scatter(orig_vol * 100, orig_ret * 100,
           color="white", s=150, zorder=5,
           marker="D", edgecolors="black",
           label=f"Your Portfolio (Sharpe={orig_sharpe:.2f})")

ax.set_title("Efficient Frontier — 10,000 Random Portfolios")
ax.set_xlabel("Annual Volatility / Risk (%)")
ax.set_ylabel("Annual Return (%)")
ax.legend()

plt.tight_layout()
plt.savefig("outputs/05_efficient_frontier.png", dpi=150)
plt.show()
print("Chart saved to outputs/05_efficient_frontier.png")