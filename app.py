import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from scipy.optimize import minimize

st.set_page_config(page_title="Portfolio Risk Analyzer", layout="wide")
st.title("📊 Portfolio Risk Analyzer")
st.caption("Enter stocks and weights to see risk metrics, Monte Carlo simulation, and the efficient frontier")

# ── Sidebar inputs ───────────────────────────────────────────────────
st.sidebar.header("Portfolio Setup")
tickers_input = st.sidebar.text_input("Tickers (comma separated)", "TCS.NS, INFY.NS, RELIANCE.NS")
weights_input = st.sidebar.text_input("Weights (comma separated, must sum to 1)", "0.5, 0.3, 0.2")
start_date = st.sidebar.date_input("Start date", pd.to_datetime("2019-01-01"))
run_button = st.sidebar.button("Run Analysis")

if run_button:
    tickers = [t.strip() for t in tickers_input.split(",")]
    weights = np.array([float(w.strip()) for w in weights_input.split(",")])

    if abs(weights.sum() - 1) > 0.01:
        st.error("Weights must sum to 1.0")
        st.stop()

    with st.spinner("Downloading data..."):
        raw = yf.download(tickers, start=start_date, auto_adjust=True)
        prices = raw["Close"]
        returns = prices.pct_change().dropna()
        portfolio_returns = returns.dot(weights).squeeze()

    TRADING_DAYS = 252
    RISK_FREE = 0.07

    # ── Risk metrics ─────────────────────────────────────────────────
    mu, sigma = portfolio_returns.mean(), portfolio_returns.std()
    historical_var = np.percentile(portfolio_returns, 5)
    cvar = portfolio_returns[portfolio_returns <= historical_var].mean()
    sharpe = ((mu - RISK_FREE/TRADING_DAYS) / sigma) * np.sqrt(TRADING_DAYS)
    cumulative = (1 + portfolio_returns).cumprod()
    max_dd = ((cumulative - cumulative.cummax()) / cumulative.cummax()).min()
    annual_return = mu * TRADING_DAYS
    annual_vol = sigma * np.sqrt(TRADING_DAYS)

    # ── Metric cards ─────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Annual Return", f"{annual_return*100:.2f}%")
    col2.metric("Annual Volatility", f"{annual_vol*100:.2f}%")
    col3.metric("Sharpe Ratio", f"{sharpe:.2f}")
    col4.metric("Max Drawdown", f"{max_dd*100:.2f}%")

    col5, col6 = st.columns(2)
    col5.metric("VaR 95% (daily)", f"{historical_var*100:.2f}%")
    col6.metric("CVaR 95% (daily)", f"{cvar*100:.2f}%")

    tab1, tab2, tab3 = st.tabs(["Performance", "Monte Carlo", "Efficient Frontier"])

    # ── Tab 1: Performance ──────────────────────────────────────────
    with tab1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=cumulative.index, y=cumulative,
                                 name="Portfolio", line=dict(color="steelblue")))
        fig.update_layout(title="Cumulative Portfolio Growth",
                          xaxis_title="Date", yaxis_title="Growth of ₹1")
        st.plotly_chart(fig, use_container_width=True)

    # ── Tab 2: Monte Carlo ───────────────────────────────────────────
    with tab2:
        np.random.seed(42)
        n_sims, n_days = 2000, 252
        sims = np.zeros((n_days, n_sims))
        for i in range(n_sims):
            p = [100]
            for d in range(n_days - 1):
                p.append(p[-1] * (1 + np.random.normal(mu, sigma)))
            sims[:, i] = p

        final_vals = sims[-1, :]
        p5, p50, p95 = np.percentile(final_vals, [5, 50, 95])

        fig2 = go.Figure()
        for i in range(0, n_sims, 20):
            fig2.add_trace(go.Scatter(y=sims[:, i], mode="lines",
                          line=dict(color="lightblue", width=0.5),
                          opacity=0.15, showlegend=False))
        fig2.add_trace(go.Scatter(y=np.percentile(sims, 5, axis=1),
                      name="5th %ile (VaR)", line=dict(color="red", width=2)))
        fig2.add_trace(go.Scatter(y=np.percentile(sims, 50, axis=1),
                      name="Median", line=dict(color="green", width=2)))
        fig2.add_trace(go.Scatter(y=np.percentile(sims, 95, axis=1),
                      name="95th %ile", line=dict(color="blue", width=2)))
        fig2.update_layout(title=f"Monte Carlo — {n_sims} simulated 1-year paths")
        st.plotly_chart(fig2, use_container_width=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Worst case (5%)", f"₹{p5:.2f}")
        c2.metric("Median", f"₹{p50:.2f}")
        c3.metric("Best case (95%)", f"₹{p95:.2f}")

    # ── Tab 3: Efficient Frontier ─────────────────────────────────────
    with tab3:
        mean_returns = returns.mean()
        cov_matrix = returns.cov()

        def neg_sharpe(w):
            r = np.dot(w, mean_returns) * TRADING_DAYS
            v = np.sqrt(np.dot(w.T, np.dot(cov_matrix, w))) * np.sqrt(TRADING_DAYS)
            return -(r - RISK_FREE) / v

        cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1}
        bnds = tuple((0, 1) for _ in tickers)
        init = np.array([1/len(tickers)] * len(tickers))
        opt = minimize(neg_sharpe, init, method="SLSQP", bounds=bnds, constraints=cons)
        opt_w = opt.x
        opt_ret = np.dot(opt_w, mean_returns) * TRADING_DAYS
        opt_vol = np.sqrt(np.dot(opt_w.T, np.dot(cov_matrix, opt_w))) * np.sqrt(TRADING_DAYS)

        rand_rets, rand_vols = [], []
        for _ in range(3000):
            w = np.random.random(len(tickers))
            w /= w.sum()
            rand_rets.append(np.dot(w, mean_returns) * TRADING_DAYS)
            rand_vols.append(np.sqrt(np.dot(w.T, np.dot(cov_matrix, w))) * np.sqrt(TRADING_DAYS))

        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=rand_vols, y=rand_rets, mode="markers",
                      marker=dict(size=4, color="lightblue"), name="Random portfolios"))
        fig3.add_trace(go.Scatter(x=[opt_vol], y=[opt_ret], mode="markers",
                      marker=dict(size=15, color="red", symbol="star"), name="Optimal"))
        fig3.update_layout(title="Efficient Frontier",
                          xaxis_title="Volatility", yaxis_title="Return")
        st.plotly_chart(fig3, use_container_width=True)

        st.subheader("Optimal Weights")
        for t, w in zip(tickers, opt_w):
            st.write(f"**{t}**: {w*100:.2f}%")
else:
    st.info("Set your portfolio in the sidebar and click 'Run Analysis'")