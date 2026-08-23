# EXPERIMENT 1 CONFIGURATION SPECIFICATION (FROZEN)

**Experiment ID:** `EXP-001-CONTROLLED-BENCHMARK`  
**Registration Date:** August 24, 2026  
**Status:** `FROZEN_READY` (Immutable Pre-Registered Protocol)

---

## 1. Dataset & Temporal Scope

- **Dataset Identifier:** `BTCUSDT_microstructure_dataset_v1.0.0`
- **Asset / Symbol:** `BTCUSDT`
- **Market Segment:** Spot Market
- **Sampling Frequency:** $1.0\text{ second}$ causal right-closed bars: $(t - 1\text{s}, t]$ labeled at $t$.
- **Full Period Start:** `2023-11-14T22:13:20.992000+00:00` ($1700000000992\text{ ms}$)
- **Full Period End:** `2023-11-14T22:21:41.000000+00:00` ($1700000501000\text{ ms}$)
- **Total Dataset Size:** $502$ bars ($60$ purged bars, $442$ active bars)

---

## 2. Chronological Partitions & Purge Gaps

Strict chronological ordering is enforced. Shuffling is prohibited.

1. **Training Partition ($60\%$):**
   - Sample Count: $301\text{ bars}$
   - Start UTC: `2023-11-14T22:13:20.992000+00:00`
   - End UTC: `2023-11-14T22:18:20.976000+00:00`
2. **Purge Gap 1:** $30\text{ bars}$ ($30\text{ seconds}$ forward horizon buffer)
3. **Validation Partition ($20\%$):**
   - Sample Count: $70\text{ bars}$
   - Start UTC: `2023-11-14T22:18:51.934000+00:00`
   - End UTC: `2023-11-14T22:20:00.996000+00:00`
4. **Purge Gap 2:** $30\text{ bars}$ ($30\text{ seconds}$ forward horizon buffer)
5. **Test Partition ($20\%$ - SEALED & UNTOUCHED):**
   - Sample Count: $71\text{ bars}$
   - Status: **SEALED** (Zero tuning, zero feature selection, zero threshold adjustment)
   - Start UTC: `2023-11-14T22:20:31.990000+00:00`
   - End UTC: `2023-11-14T22:21:41.000000+00:00`

---

## 3. Microstructure Feature List (16 Dimensions)

All features are strictly backward-looking ($\le t$) and scaled using `StandardScaler` fitted exclusively on the training partition:

1. `mid_price`: Midpoint of best bid and best ask: $(P_{\text{bid}} + P_{\text{ask}}) / 2.0$.
2. `spread`: Top-of-book bid-ask spread: $P_{\text{ask}} - P_{\text{bid}}$.
3. `spread_pct`: Percentage spread: $\text{spread} / \text{mid\_price}$.
4. `OBI_1`: Level-1 Order Book Imbalance: $(V_{\text{bid,1}} - V_{\text{ask,1}}) / (V_{\text{bid,1}} + V_{\text{ask,1}})$.
5. `OBI_5`: Cumulative Level-5 Order Book Imbalance: $(\sum_{i=1}^5 V_{\text{bid,i}} - \sum_{i=1}^5 V_{\text{ask,i}}) / (\sum_{i=1}^5 V_{\text{bid,i}} + \sum_{i=1}^5 V_{\text{ask,i}})$.
6. `OBI_10`: Cumulative Level-10 Order Book Imbalance: $(\sum_{i=1}^{10} V_{\text{bid,i}} - \sum_{i=1}^{10} V_{\text{ask,i}}) / (\sum_{i=1}^{10} V_{\text{bid,i}} + \sum_{i=1}^{10} V_{\text{ask,i}})$.
7. `trade_buy_volume`: Aggressor buyer trade volume in interval $(t-1\text{s}, t]$.
8. `trade_sell_volume`: Aggressor seller trade volume in interval $(t-1\text{s}, t]$.
9. `trade_imbalance`: Trade flow imbalance: $(V_{\text{buy}} - V_{\text{sell}}) / (V_{\text{buy}} + V_{\text{sell}})$.
10. `trade_count`: Total trade events in interval $(t-1\text{s}, t]$.
11. `volume`: Total trade volume ($V_{\text{buy}} + V_{\text{sell}}$).
12. `return_1s`: 1-bar lagged mid-price return: $(P_t - P_{t-1}) / P_{t-1}$.
13. `return_5s`: 5-bar lagged mid-price return: $(P_t - P_{t-5}) / P_{t-5}$.
14. `return_10s`: 10-bar lagged mid-price return: $(P_t - P_{t-10}) / P_{t-10}$.
15. `return_30s`: 30-bar lagged mid-price return: $(P_t - P_{t-30}) / P_{t-30}$.
16. `rolling_volatility`: 60-bar rolling standard deviation of 1-second log returns.

---

## 4. Target Labeling & Prediction Horizon

- **Prediction Horizon ($h$):** $10\text{ seconds}$ ($10\text{ bars}$ ahead).
- **Target Formulation:**
  $$r_{t \rightarrow t+10\text{s}} = \frac{P_{t+10\text{s}} - P_t}{P_t}$$
- **Ternary Threshold ($\theta$):** $0.0002$ ($2.0\text{ bps}$).
  - `UP` ($+1$): $r_{t \rightarrow t+10\text{s}} > +0.0002$
  - `DOWN` ($-1$): $r_{t \rightarrow t+10\text{s}} < -0.0002$
  - `FLAT` ($0$): $-0.0002 \le r_{t \rightarrow t+10\text{s}} \le +0.0002$

---

## 5. Model Specifications

1. **Baseline Model (Logistic Regression):**
   - Multiclass `lbfgs` solver, $L_2$ regularization penalty ($C = 1.0$), `class_weight='balanced'`, `random_state=42`.
2. **Primary Model (CatBoost Classifier):**
   - `iterations=500`, `learning_rate=0.03`, `depth=6`, `loss_function='MultiClass'`, `eval_metric='MultiClass'`, `early_stopping_rounds=50` on validation set, `random_seed=42`.

---

## 6. Execution, Transaction Friction & Risk Rules

- **Starting Capital:** $\text{INR } 100.00$ simulated accounting scale.
- **Position Sizing:** $100\%$ available cash ($95\%$ notional allocation to cover initial fee buffer).
- **Max Simultaneous Positions:** $1$ concurrent position.
- **Long/Short Restrictions:** Spot Long Only (Zero margin borrowing, zero shorting, zero leverage).
- **Holding Period:** $10\text{ bars}$ ($10\text{ seconds}$) fixed duration.
- **Execution Mechanism:**
  - Taker BUY: Executes against Ask liquidity with L2 order-book depth walking $+$ $2.0\text{ bps}$ fixed slippage.
  - Taker SELL: Executes against Bid liquidity with L2 order-book depth walking $-$ $2.0\text{ bps}$ fixed slippage.
  - Midpoint fills: Strictly prohibited.
- **Transaction Costs:**
  - Taker Exchange Fee: $10.0\text{ bps}$ per leg ($20.0\text{ bps}$ round-trip).
  - Fixed Adverse Slippage: $2.0\text{ bps}$ per leg ($4.0\text{ bps}$ round-trip).
  - Bid-Ask Spread: Dynamic crossing of full spread.
- **Decision Engine (NetEV Gate):**
  $$\text{GrossEV} = P(\text{UP}) \cdot \theta - P(\text{DOWN}) \cdot \theta + P(\text{FLAT}) \cdot 0$$
  $$\text{NetEV} = \text{GrossEV} - (\text{RoundTripFees} + \text{Spread} + \text{RoundTripSlippage})$$
  - Trade Approval Condition: $\text{NetEV} \ge 0.0001$ ($+1.0\text{ bps}$) AND $P(\text{UP}) \ge 0.35$.

---

## 7. Integrity & Sealing Confirmation

- **Random Seed:** $42$ fixed globally.
- **Test Set Status:** **SEALED AND UNTOUCHED**.
- **Execution Mandate:** The test partition will be evaluated exactly once upon completion of the validated training and calibration workflow.
