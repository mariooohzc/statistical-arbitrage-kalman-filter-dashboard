````markdown
# Pairs Trading Kalman Dashboard

A pairs trading research and simulation project that compares a Simple Moving Average (SMA) baseline with a Kalman filter model for mean-reversion trading signals. The project includes cointegration testing, transaction-cost-adjusted backtesting, parameter sensitivity analysis, and dashboard-based trade monitoring.

## Overview

This project was built as part of my onboarding project at 3forge. The goal was to design and implement a pairs trading simulation dashboard that can process historical price data in a live-style workflow, generate trading signals, track positions, and evaluate strategy performance.

The project focuses on two modelling approaches:

1. **Simple Moving Average (SMA) baseline**
   - Computes a hedge-ratio-adjusted spread.
   - Uses a rolling mean and rolling standard deviation to calculate a z-score.
   - Generates entry and exit signals based on z-score thresholds.

2. **Kalman filter model**
   - Models the fair spread as a hidden latent state.
   - Updates the estimated fair spread recursively as new observations arrive.
   - Uses the Kalman innovation and innovation variance to construct a Kalman z-score.

The project also evaluates whether selected asset pairs are statistically suitable for pairs trading using Engle-Granger cointegration tests and ADF tests on the residual spread.

## Key Features

- Hedge ratio estimation using OLS
- Engle-Granger cointegration testing
- ADF test on residual spread
- SMA rolling z-score signal generation
- Kalman filter-based adaptive spread estimation
- Long/short spread trading logic
- Transaction-cost-adjusted backtesting
- Gross and net PnL calculation
- Sharpe ratio, drawdown, win rate, profit factor, and holding period metrics
- Kalman parameter sensitivity analysis over different \(Q\) and \(R\) values
- Dashboard interface for simulation control and trade monitoring

## Methodology

### Spread Definition

For two asset prices \(P_{1,t}\) and \(P_{2,t}\), the spread is defined as:

\[
S_t = P_{1,t} - \beta P_{2,t}
\]

where \(\beta\) is the hedge ratio estimated using OLS on the training period.

### SMA Baseline

The SMA model calculates a rolling z-score:

\[
Z_t = \frac{S_t - \mu_t}{\sigma_t}
\]

where \(\mu_t\) and \(\sigma_t\) are the rolling mean and rolling standard deviation of the spread.

Trading rules:

- Open short spread if \(Z_t > 2\)
- Open long spread if \(Z_t < -2\)
- Close position if \(|Z_t| < 0.5\)

### Kalman Filter Model

The Kalman filter treats the fair spread as a hidden state:

\[
X_t = X_{t-1} + \epsilon_t, \quad \epsilon_t \sim N(0, Q)
\]

\[
S_t = X_t + \eta_t, \quad \eta_t \sim N(0, R)
\]

The Kalman z-score is computed as:

\[
Z^{Kalman}_t = \frac{v_t}{\sqrt{F_t}}
\]

where \(v_t\) is the innovation and \(F_t\) is the innovation variance.

## Results Summary

The project evaluated two ETF pairs:

- **SPY / IVV**
- **GLD / IAU**

The first 20% of each dataset was used as the training period for hedge ratio estimation and cointegration testing. The remaining 80% was used for out-of-sample backtesting.

### Cointegration Results

| Pair | Hedge Ratio | Cointegration p-value | ADF Residual p-value | Interpretation |
|---|---:|---:|---:|---|
| SPY / IVV | 0.999 | \(2.10 \times 10^{-9}\) | \(1.79 \times 10^{-10}\) | Passed |
| GLD / IAU | 4.983 | 0.505 | 0.270 | Failed |

SPY/IVV passed the cointegration check, suggesting that its residual spread was stationary during the training period. GLD/IAU did not pass the cointegration check, meaning there was insufficient evidence that its residual spread was mean-reverting during the training period.

### Baseline Backtest Results

| Pair | Model | Gross PnL | Net PnL | Gross Sharpe | Net Sharpe | Net Max DD | Trades | Win Rate | Profit Factor | Avg Hold Days |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SPY/IVV | SMA | 45.06 | 18.91 | 2.664 | 1.479 | -0.79 | 211 | 100.00% | -- | 4.08 |
| SPY/IVV | Kalman | 17.15 | 12.19 | 1.074 | 0.882 | -0.14 | 31 | 96.77% | 859.000 | 2.52 |
| GLD/IAU | SMA | 21.85 | 13.29 | 2.533 | 1.848 | -4.08 | 143 | 95.10% | 7.291 | 8.26 |
| GLD/IAU | Kalman | 4.02 | 1.96 | 0.750 | 0.538 | -1.16 | 17 | 88.24% | 7.413 | 3.82 |

Under the baseline parameter setting, the SMA model produced stronger net PnL and net Sharpe than the Kalman filter model for both pairs. However, the Kalman filter generally traded less frequently and had smaller drawdowns.

## Key Findings

- Pair selection is important. Economically related assets do not necessarily have a statistically stationary spread.
- SPY/IVV passed the cointegration test and behaved like a suitable pair for mean-reversion trading.
- GLD/IAU failed the cointegration test, so its backtest results should be interpreted more cautiously.
- The Kalman filter provides an adaptive framework for estimating the fair spread, but it does not automatically outperform a simpler SMA baseline.
- Transaction costs significantly reduce profitability, especially for high-frequency mean-reversion strategies with small spread deviations.
- Kalman filter performance is sensitive to the choice of process variance \(Q\) and observation variance \(R\).

## Repository Structure

```text
.
├── data/                 # Historical price datasets
├── notebooks/            # Jupyter notebooks for testing and analysis
├── reports/              # Technical report and result tables
├── dashboard/            # AMI dashboard scripts or layout files
├── src/                  # Strategy logic or helper scripts
└── README.md
````

The exact structure may vary depending on which files are included in the public repository.

## Limitations

This project is a research and simulation prototype. It is not a production trading system.

Main limitations include:

* No live brokerage execution
* No bid-ask spread or slippage model
* Simplified transaction cost assumption
* No starting cash balance or margin model
* Hedge ratio estimated using a fixed training period
* Kalman parameters require careful tuning
* Results are based on historical backtests and may not generalize to future market conditions

## Future Improvements

Possible extensions include:

* Dynamic hedge ratio estimation
* Separate validation period for Kalman parameter tuning
* More realistic transaction cost and slippage modelling
* Walk-forward backtesting
* Additional asset pairs and market regimes
* Automated pair selection using cointegration screening
* Portfolio-level risk management
* Live data integration

## Disclaimer

This project is for educational and research purposes only. It does not constitute financial advice, investment advice, or a recommendation to trade any financial instrument.

