import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# ── 1. Portfolio definition ───────────────────────────────────────────
TICKERS = ["TCS.NS", "INFY.NS", "RELIANCE.NS"]
WEIGHTS = np.array([0.50, 0.30, 0.20])
START   = "2019-01-01"
END     = "2024-01-01"

os.makedirs("outputs", exist_ok=True)

# ── 2. Download price data ────────────────────────────────────────────
print("Downloading data...")
raw    = yf.download(TICKERS, start=START, end=END, auto_adjust=True)
prices = raw["Close"]
prices.to_csv("outputs/prices.csv")
print(f"Got {len(prices)} trading days of data")

# ── 3. Daily returns ──────────────────────────────────────────────────
returns = prices.pct_change().dropna()
returns.to_csv("outputs/returns.csv")

# ── 4. Portfolio return series ────────────────────────────────────────
portfolio_returns = returns.dot(WEIGHTS)

# ── 5. Print basic stats ──────────────────────────────────────────────
print("\n── Portfolio Stats ──────────────────")
print(f"Avg daily return : {portfolio_returns.mean()*100:.4f}%")
print(f"Daily volatility : {portfolio_returns.std()*100:.4f}%")
print(f"Best day         : {portfolio_returns.max()*100:.2f}%")
print(f"Worst day        : {portfolio_returns.min()*100:.2f}%")
print(f"Total days       : {len(portfolio_returns)}")

# ── 6. Plot 1 — stock prices ──────────────────────────────────────────
fig, axes = plt.subplots(3, 1, figsize=(12, 12))

prices.plot(ax=axes[0], title="Stock Prices Over Time (2019–2024)")
axes[0].set_ylabel("Price (₹)")
axes[0].legend(TICKERS)

# ── 7. Plot 2 — daily portfolio returns ───────────────────────────────
portfolio_returns.plot(ax=axes[1],
                       title="Portfolio Daily Returns",
                       color="steelblue",
                       alpha=0.7)
axes[1].axhline(0, color="red", linewidth=0.8, linestyle="--")
axes[1].set_ylabel("Daily Return")

# ── 8. Plot 3 — return distribution histogram ─────────────────────────
axes[2].hist(portfolio_returns, bins=80, color="steelblue",
             edgecolor="white", alpha=0.8)
axes[2].axvline(portfolio_returns.mean(), color="green",
                linestyle="--", label="Mean")
axes[2].axvline(portfolio_returns.quantile(0.05), color="red",
                linestyle="--", label="5th percentile (VaR)")
axes[2].set_title("Distribution of Daily Returns")
axes[2].set_xlabel("Daily Return")
axes[2].set_ylabel("Frequency")
axes[2].legend()

plt.tight_layout()
plt.savefig("outputs/01_data_overview.png", dpi=150)
plt.show()
print("\nChart saved to outputs/01_data_overview.png")