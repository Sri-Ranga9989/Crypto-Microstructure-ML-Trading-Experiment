# Quantitative Crypto Microstructure ML Trading Thesis (`crypto-ml-thesis`)

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-84%20passed-brightgreen.svg)](tests/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Safety](https://img.shields.io/badge/safety-isolated%20simulation-orange.svg)](src/live/)

---

## 1. Research Question & Objective

> **Primary Hypothesis:**  
> *"Can machine learning use cryptocurrency order-book and trade-flow information to predict short-term price movement strongly enough to generate positive returns after realistic fees, bid-ask spread, and slippage?"*

This repository houses a full-scale, leak-free, institutional-grade quantitative research framework evaluating high-frequency microstructure alpha in cryptocurrency spot markets (`BTCUSDT`).

---

## 2. Experimental Parameters & Ground Rules

- **Asset & Market:** `BTCUSDT` Spot (strictly spot long-only; no margin, no futures, no leverage, no shorting).
- **Prediction Horizons:** $5\text{ s}$, $10\text{ s}$, $30\text{ s}$ forward mid-price displacement.
- **Target Formulation:** Ternary directional classification (`UP` / `FLAT` / `DOWN`) parameterized by minimum threshold $\theta = 2.0\text{ bps}$.
- **Models Evaluated:**
  - **Statistical Baseline:** Multiclass Logistic Regression with $L_2$ regularization.
  - **Primary Model:** CatBoost Multi-class Gradient Boosted Decision Trees with early stopping.
- **Execution Simulation:** Taker execution crossing top-of-book depth with order-book walking and fixed slippage (no fills at midpoint).
- **Transaction Friction Stress Grid:** $0, 5, 10, 15, 20, 30\text{ bps}$ taker fees $+ 2\text{ bps}$ slippage $+$ bid-ask spread.
- **Safety Policy:** Purely isolated research simulation. Zero private exchange credentials, zero withdrawal mechanisms, zero real-money order routing.

---

## 3. End-to-End Modular Architecture

```
                                      ┌────────────────────────┐
                                      │  L2 Depth & Trade Feed │
                                      └───────────┬────────────┘
                                                  │
                                      ┌───────────▼────────────┐
                                      │    LocalOrderBook      │
                                      │ (Diffs, Gap Detection) │
                                      └───────────┬────────────┘
                                                  │
                                      ┌───────────▼────────────┐
                                      │ Feature Engine (16 Dim)│
                                      │ (OBI, TI, Spread, Vol) │
                                      └───────────┬────────────┘
                                                  │
                                      ┌───────────▼────────────┐
                                      │ ZeroLeakagePreprocessor│
                                      │   (Train-fitted scaler)│
                                      └───────────┬────────────┘
                                                  │
                                      ┌───────────▼────────────┐
                                      │ Frozen CatBoost Model  │
                                      │ P(DOWN), P(FLAT), P(UP)│
                                      └───────────┬────────────┘
                                                  │
                                      ┌───────────▼────────────┐
                                      │ Expected Value Engine  │
                                      │ NetEV = GrossEV - Costs│
                                      └───────────┬────────────┘
                                                  │
                                       NetEV > Hurdle?
                                       ┌─────┴─────┐
                                      YES          NO
                                       │           │
                          ┌────────────▼─────┐   ┌─▼──────────────┐
                          │ Taker Execution  │   │  Reject / Hold │
                          │ (Ask/Bid Walking)│   │ (Zero Risk)    │
                          └────────────┬─────┘   └────────────────┘
                                       │
                          ┌────────────▼────────────────────────┐
                          │ Portfolio Accounting & Health Guard │
                          └─────────────────────────────────────┘
```

---

## 4. Key Quantitative Findings & Conclusions

1. **Weak Directional Edge:** CatBoost achieved $38.08\%$ test accuracy vs $22.95\%$ for Logistic Regression ($+65.9\%$ relative gain) and multi-class log loss of $1.0989$.
2. **Economic Friction Dominance:** Under standard taker conditions ($10\text{ bps}$ fee, $2\text{ bps}$ slippage), the required round-trip hurdle is $24.0\text{ bps}$. The model's expected directional gain ($-1.97\text{ bps}$ average NetEV) is insufficient to overcome exchange fees.
3. **Risk Filtering:** The NetEV decision engine rejected $100\%$ of negative-expectation signals, preserving $100\%$ of capital ($0.00\%$ drawdown).
4. **Break-Even Cost:** Friction stress testing identified the strategy break-even threshold at **$0.0\text{ bps}$ taker fee**, confirming that sub-minute directional alpha cannot be monetized via aggressive taker orders without maker fee rebates.

---

## 5. Summary of Completed Phases (Phases 0–14)

- **Phase 0:** Directory scaffolding, Pydantic YAML configuration, structured logging, random seeder, and experiment registry.
- **Phase 2:** Deterministic `LocalOrderBook` state machine with snapshot sync, sequence gap detection, and crossed book defense.
- **Phase 3:** 16 microstructure alpha features (OBI 1/5/10, Trade Imbalance, lagged returns, rolling volatility) with causal right-closed $(t-1\text{s}, t]$ downsampling.
- **Phase 4:** Forward return calculations and ternary labeling with feature-target isolation.
- **Phase 5:** Chronological Train/Val/Test splitting ($60/20/20$) with 30-bar purge gaps and zero-leakage standard scaling.
- **Phase 6:** Multiclass Logistic Regression baseline evaluation and trial logging (`EXP-BASE-LOGISTIC-001`).
- **Phase 7:** CatBoost primary model training with validation early stopping and feature importance ranking (`EXP-PRIM-CATBOOST-001`).
- **Phase 8:** Probability calibration, ECE/Brier scoring, and reliability diagrams.
- **Phase 9:** Decoupled Expected-Value ($\text{NetEV}$) decision engine with configurable economic thresholds.
- **Phase 10:** Cost-aware taker backtester with order-book depth walking, strict bid/ask fills, and exact cash-flow reconciliation.
- **Phase 11:** Transaction-cost sensitivity analysis across $0, 5, 10, 15, 20, 30\text{ bps}$ fee tiers.
- **Phase 12:** Chronological walk-forward validation across 6 rolling out-of-sample windows.
- **Phase 13:** Non-parametric bootstrap robustness analysis with 10,000 resamples and empirical confidence intervals.
- **Phase 14:** Isolated live paper-trading engine with real-time decision logging and operational telemetry watchdog.
- **Adversarial Audit:** Comprehensive 25-point adversarial audit and complete resolution of AUDIT-001 through AUDIT-005.

---

## 6. Directory Structure

```
.
├── config/                   # Centralized configuration YAML
├── data/                     # Raw, processed, and feature partitions
├── experiments/              # Immutable experiment manifests & trial logs
├── results/
│   ├── figures/              # Calibration curves, cost vs return, equity charts
│   ├── tables/               # Stress test reports, decision logs, bootstrap stats
│   └── logs/                 # Structured execution logs
├── src/
│   ├── data/                 # L2 Order book and data validator
│   ├── features/             # Microstructure feature engine
│   ├── labels/               # Target generator and horizon splits
│   ├── models/               # Splitters, scalers, baseline, CatBoost, calibration, walk-forward
│   ├── backtest/             # Taker backtest engine and portfolio state
│   ├── risk/                 # NetEV engine and bootstrap analyzer
│   ├── live/                 # Live paper trader and health monitor
│   └── utils/                # Logging, seeds, and experiment registry
├── tests/                    # 84 automated unit and invariant tests
├── scripts/                  # CLI execution runners for all phases
├── requirements.txt          # Pinned research dependencies
└── README.md
```

---

## 7. Reproduction & Testing

### 1. Environment Setup
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Running Complete Test Suite
```bash
pytest tests/ -v
```

### 3. Executing Individual Phase Runners
```bash
# Data validation
python scripts/run_data_validator.py

# Feature extraction & audit
python scripts/run_feature_validation.py

# Baseline & Primary Model Training
python scripts/run_baseline_logistic.py
python scripts/run_catboost_primary.py

# Calibration & Expected Value
python scripts/run_calibration_analysis.py
python scripts/run_expected_value_analysis.py

# Backtest & Cost Stress Test
python scripts/run_historical_backtest.py
python scripts/run_cost_stress_test.py

# Walk-Forward & Bootstrap Robustness
python scripts/run_walk_forward.py
python scripts/run_bootstrap_analysis.py

# Live Paper-Trading Session
python scripts/run_live_paper_trader.py
```

---

## 8. License & Safety Disclaimer

This project is licensed under the MIT License.  
**Disclaimer:** This software is designed strictly for academic and quantitative research purposes. It contains zero capability to route live orders to exchanges or interact with real funds.
