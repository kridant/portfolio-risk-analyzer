import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs("outputs", exist_ok=True)

# ── 1. Load data ───────────────────────────────────────────────────────
returns  = pd.read_csv("outputs/returns.csv", index_col=0, parse_dates=True)
weights  = np.array([0.50, 0.30, 0.20])
portfolio_returns = returns.dot(weights).squeeze()

# ── 2. Calculate inputs for simulation ────────────────────────────────
mean_return = portfolio_returns.mean()    # average daily return
std_return  = portfolio_returns.std()     # daily volatility
last_price  = 100                         # assume we start with ₹100

NUM_SIMULATIONS = 10000                   # number of future paths
NUM_DAYS        = 252                     # 1 trading year into the future

# ── 3. Run Monte Carlo simulation ─────────────────────────────────────
np.random.seed(42)                        # makes results reproducible

# Create empty matrix to store all paths
# Shape: (252 days) × (10000 simulations)
simulation_results = np.zeros((NUM_DAYS, NUM_SIMULATIONS))

for i in range(NUM_SIMULATIONS):
    prices = [last_price]

    for d in range(NUM_DAYS - 1):
        # Draw one random daily return from normal distribution
        random_return = np.random.normal(mean_return, std_return)

        # Apply it to current price
        next_price = prices[-1] * (1 + random_return)
        prices.append(next_price)

    simulation_results[:, i] = prices

# ── 4. Extract statistics from simulation ─────────────────────────────
final_values = simulation_results[-1, :]   # all 10000 final prices

percentile_5  = np.percentile(final_values, 5)   # VaR boundary
percentile_50 = np.percentile(final_values, 50)  # median outcome
percentile_95 = np.percentile(final_values, 95)  # best case boundary

mc_var = (percentile_5 - last_price) / last_price  # 1-year VaR

# ── 5. Print results ──────────────────────────────────────────────────
print("=" * 45)
print("     MONTE CARLO SIMULATION RESULTS")
print("=" * 45)
print(f"\n  Simulations run     : {NUM_SIMULATIONS:,}")
print(f"  Time horizon        : {NUM_DAYS} days (1 year)")
print(f"  Starting value      : ₹{last_price}")
print(f"\n  After 1 year:")
print(f"  Best case  (95th %) : ₹{percentile_95:.2f}")
print(f"  Median     (50th %) : ₹{percentile_50:.2f}")
print(f"  Worst case  (5th %) : ₹{percentile_5:.2f}")
print(f"\n  1-Year VaR (95%)    : {mc_var*100:.2f}%")
print(f"  Meaning: 95% chance your ₹100 won't")
print(f"  fall below ₹{percentile_5:.2f} over next year")
print("=" * 45)

# ── 6. Plot — Monte Carlo fan chart ───────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(12, 10))

# Chart 1 — fan of paths
# Plot every path but very transparent — together they form the fan
axes[0].plot(simulation_results[:, :200],    # plot 200 paths (not all 10k)
             alpha=0.02,
             color="steelblue",
             linewidth=0.5)

# Overlay the key percentile lines
axes[0].plot(np.percentile(simulation_results, 5,  axis=1),
             color="red",   linewidth=2, label="5th percentile (worst case)")
axes[0].plot(np.percentile(simulation_results, 50, axis=1),
             color="green", linewidth=2, label="Median")
axes[0].plot(np.percentile(simulation_results, 95, axis=1),
             color="blue",  linewidth=2, label="95th percentile (best case)")

axes[0].axhline(last_price, color="gray", linewidth=1,
                linestyle="--", label="Starting value ₹100")
axes[0].set_title("Monte Carlo Simulation — 10,000 Portfolio Paths (1 Year)")
axes[0].set_xlabel("Trading Days")
axes[0].set_ylabel("Portfolio Value (₹)")
axes[0].legend()

# Chart 2 — distribution of final values
axes[1].hist(final_values, bins=100,
             color="steelblue", edgecolor="white", alpha=0.7)
axes[1].axvline(percentile_5,  color="red",   linewidth=2,
                linestyle="--", label=f"5th %ile = ₹{percentile_5:.1f} (VaR)")
axes[1].axvline(percentile_50, color="green", linewidth=2,
                linestyle="--", label=f"Median  = ₹{percentile_50:.1f}")
axes[1].axvline(percentile_95, color="blue",  linewidth=2,
                linestyle="--", label=f"95th %ile = ₹{percentile_95:.1f}")
axes[1].set_title("Distribution of Portfolio Values After 1 Year")
axes[1].set_xlabel("Final Portfolio Value (₹)")
axes[1].set_ylabel("Number of Simulations")
axes[1].legend()

plt.tight_layout()
plt.savefig("outputs/03_monte_carlo.png", dpi=150)
plt.show()
print("\nChart saved to outputs/03_monte_carlo.png")