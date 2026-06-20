# 📊 Portfolio Risk Analyzer

A quantitative finance tool that analyzes investment portfolio risk using Value at Risk (VaR), Monte Carlo simulation, and Modern Portfolio Theory. Built to understand how banks and fund managers measure and manage risk.

 Built with Python, scipy, and Streamlit

---

## Problem Statement

Given a portfolio of stocks and their allocation weights, how much money could an investor realistically lose, and how should they allocate their capital to get the best return for the risk they're taking?

This project answers that with the same techniques used by real risk desks: VaR, CVaR, Monte Carlo simulation, and the Efficient Frontier.

---

## Features

- **Risk Metrics** — Historical & Parametric VaR, CVaR (Expected Shortfall), Sharpe Ratio, Max Drawdown
- **Benchmark Comparison** — Portfolio performance vs Nifty 50
- **Monte Carlo Simulation** — 10,000 simulated 1-year portfolio paths to estimate future risk
- **Efficient Frontier** — Finds the mathematically optimal portfolio weights using SLSQP optimization
- **Interactive Dashboard** — Built with Streamlit, accepts any custom portfolio

---

## Tech Stack

| Category | Tools |
|---|---|
| Data | `yfinance`, `pandas`, `numpy` |
| Risk Modeling | `scipy.stats`, `scipy.optimize` |
| Visualization | `matplotlib`, `plotly` |
| Dashboard | `streamlit` |

---

## Project Structure

```
portfolio-risk-analyzer/
├── src/
│   ├── fetch_data.py      # Data download + EDA
│   ├── metrics.py         # VaR, CVaR, Sharpe, Drawdown
│   ├── simulation.py      # Monte Carlo engine
│   ├── benchmark.py       # vs Nifty 50 comparison
│   └── optimize.py        # Efficient Frontier optimizer
├── app.py                 # Streamlit dashboard
├── outputs/                # Generated charts and reports
└── requirements.txt
```

---

## Sample Results

**Portfolio:** 50% TCS, 30% Infosys, 20% Reliance (2019–2024)

| Metric | Value |
|---|---|
| Annual Return | 15.43% |
| Annual Volatility | 18.76% |
| Sharpe Ratio | 0.45 |
| VaR 95% (daily) | -1.74% |
| CVaR 95% (daily) | -2.63% |
| Max Drawdown | -38.21% |

After running the optimizer, the **Efficient Frontier** found a better allocation (62% TCS, 28% Infosys, 10% Reliance) improving the Sharpe Ratio to **0.62** — higher return, lower risk.

![Monte Carlo Simulation]
![Efficient Frontier]

---

## How to Run

```bash
git clone https://github.com/yourusername/portfolio-risk-analyzer.git
cd portfolio-risk-analyzer
pip install -r requirements.txt

python src/fetch_data.py     # Step 1 — fetch data
python src/metrics.py        # Step 2 — risk metrics
python src/simulation.py     # Step 3 — Monte Carlo
python src/benchmark.py      # Step 4 — vs Nifty 50
python src/optimize.py       # Step 5 — Efficient Frontier

streamlit run app.py         # Step 6 — launch dashboard
```

---

## Key Concepts Used

- **VaR (Value at Risk)** — worst-case loss at a given confidence level, calculated both historically and parametrically
- **Monte Carlo Simulation** — applies the Markov property (each day's price depends only on the previous day) to simulate 10,000 possible portfolio futures
- **Modern Portfolio Theory** — uses the covariance matrix to find the weight allocation that maximizes risk-adjusted return (Sharpe Ratio)

---

## Limitations & Future Work

- Assumes returns are normally distributed, which underestimates real market tail risk (fat tails). A future version could use a Student's t-distribution or bootstrapped historical simulation instead.
- Currently supports only long-only equity portfolios (no short selling, no other asset classes like bonds/gold).
- Static analysis — does not yet support real-time portfolio rebalancing.