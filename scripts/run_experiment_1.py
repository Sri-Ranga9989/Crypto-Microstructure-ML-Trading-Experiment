"""Experiment 1: Controlled Strategy Comparison Runner.

Evaluates exactly 6 strategies on identical test timestamps using identical execution and cost models:
1. Random Baseline
2. Short-Term Momentum
3. Order Book Imbalance (OBI)
4. Trade Flow Imbalance
5. Logistic Regression Baseline
6. CatBoost Primary Model

Strict Fairness Guarantee:
- Identical dataset, timestamps, targets, execution engine, fees, slippage, and portfolio accounting.
- Zero tuning against the test set.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest.engine import CostAwareTakerBacktester
from src.config import load_config
from src.labels.target_generator import TargetGenerator
from src.models.baseline import LogisticRegressionBaseline
from src.models.catboost_model import CatBoostMicrostructureModel
from src.models.splitter import ZeroLeakagePreprocessor
from src.risk.expected_value import DecisionThresholds
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def run_experiment_1() -> Dict[str, Any]:
    set_seed(42)
    logger = get_logger("experiment_1", log_dir=str(PROJECT_ROOT / "results/logs"), log_file="experiment_1.log")
    logger.info("Starting Controlled Research Experiment 1.")

    processed_dir = PROJECT_ROOT / "data/processed"
    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "val.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")

    # Load frozen config
    cfg = load_config(PROJECT_ROOT / "config/experiment_1.yaml")
    feature_cols = cfg.features.feature_names
    target_col = "target_label_10s"
    theta = cfg.targets.threshold_theta

    # Prepare features and labels
    scaled_feature_cols = [f"scaled_{c}" for c in feature_cols]
    target_gen = TargetGenerator()

    # Preprocessor fit strictly on train
    preprocessor = ZeroLeakagePreprocessor(scaler_type="StandardScaler")
    preprocessor.fit(train_df[feature_cols])

    # Separate features and targets
    X_train, y_train = target_gen.separate_features_and_targets(train_df, scaled_feature_cols, target_col)
    X_val, y_val = target_gen.separate_features_and_targets(val_df, scaled_feature_cols, target_col)
    X_test, y_test = target_gen.separate_features_and_targets(test_df, scaled_feature_cols, target_col)

    n_test_samples = len(X_test)
    test_timestamps = test_df.iloc[:n_test_samples]["timestamp"].values

    # Shared backtesting parameters
    thresholds = DecisionThresholds(
        min_net_ev=cfg.expected_value.min_net_ev_threshold,
        min_win_prob=0.35,
        default_target_return=theta,
    )
    backtester_params = {
        "initial_capital": cfg.backtest.initial_capital_inr,
        "taker_fee_bps": cfg.backtest.taker_fee_bps,
        "fixed_slippage_bps": cfg.backtest.fixed_slippage_bps,
        "holding_period_bars": 10,
        "thresholds": thresholds,
    }

    # Data structures for tracking
    all_predictions: Dict[str, np.ndarray] = {}
    all_discrete_preds: Dict[str, np.ndarray] = {}
    strategy_results: List[Dict[str, Any]] = []
    all_trade_records: List[Dict[str, Any]] = []

    # --------------------------------------------------------------------------
    # STRATEGY 1: RANDOM BASELINE
    # --------------------------------------------------------------------------
    # Deterministic generation using Dirichlet(1, 1, 1) over simplex with seed 42
    rng = np.random.RandomState(42)
    s1_probs = rng.dirichlet(alpha=[1.0, 1.0, 1.0], size=n_test_samples)
    s1_discrete = np.array([-1 if p[0] == max(p) else (1 if p[2] == max(p) else 0) for p in s1_probs])
    all_predictions["1_RANDOM_BASELINE"] = s1_probs
    all_discrete_preds["1_RANDOM_BASELINE"] = s1_discrete

    # --------------------------------------------------------------------------
    # STRATEGY 2: SHORT-TERM MOMENTUM
    # --------------------------------------------------------------------------
    # Uses return_10s: return > +theta -> UP (P_UP=1.0), return < -theta -> DOWN (P_DOWN=1.0), else FLAT (P_FLAT=1.0)
    ret_10s = test_df.iloc[:n_test_samples]["return_10s"].values
    s2_probs = np.zeros((n_test_samples, 3), dtype=float)
    for i, r in enumerate(ret_10s):
        if r > theta:
            s2_probs[i] = [0.0, 0.0, 1.0] # UP
        elif r < -theta:
            s2_probs[i] = [1.0, 0.0, 0.0] # DOWN
        else:
            s2_probs[i] = [0.0, 1.0, 0.0] # FLAT
    s2_discrete = np.array([-1 if p[0] == 1.0 else (1 if p[2] == 1.0 else 0) for p in s2_probs])
    all_predictions["2_SHORT_TERM_MOMENTUM"] = s2_probs
    all_discrete_preds["2_SHORT_TERM_MOMENTUM"] = s2_discrete

    # --------------------------------------------------------------------------
    # STRATEGY 3: ORDER BOOK IMBALANCE (OBI_1)
    # --------------------------------------------------------------------------
    # OBI_1 > 0.20 -> UP, OBI_1 < -0.20 -> DOWN, else FLAT
    obi_threshold = 0.20
    obi_vals = test_df.iloc[:n_test_samples]["OBI_1"].values
    s3_probs = np.zeros((n_test_samples, 3), dtype=float)
    for i, o in enumerate(obi_vals):
        if o > obi_threshold:
            s3_probs[i] = [0.0, 0.0, 1.0] # UP
        elif o < -obi_threshold:
            s3_probs[i] = [1.0, 0.0, 0.0] # DOWN
        else:
            s3_probs[i] = [0.0, 1.0, 0.0] # FLAT
    s3_discrete = np.array([-1 if p[0] == 1.0 else (1 if p[2] == 1.0 else 0) for p in s3_probs])
    all_predictions["3_ORDER_BOOK_IMBALANCE"] = s3_probs
    all_discrete_preds["3_ORDER_BOOK_IMBALANCE"] = s3_discrete

    # --------------------------------------------------------------------------
    # STRATEGY 4: TRADE FLOW IMBALANCE
    # --------------------------------------------------------------------------
    # trade_imbalance > 0.20 -> UP, trade_imbalance < -0.20 -> DOWN, else FLAT
    ti_threshold = 0.20
    ti_vals = test_df.iloc[:n_test_samples]["trade_imbalance"].values
    s4_probs = np.zeros((n_test_samples, 3), dtype=float)
    for i, ti in enumerate(ti_vals):
        if ti > ti_threshold:
            s4_probs[i] = [0.0, 0.0, 1.0] # UP
        elif ti < -ti_threshold:
            s4_probs[i] = [1.0, 0.0, 0.0] # DOWN
        else:
            s4_probs[i] = [0.0, 1.0, 0.0] # FLAT
    s4_discrete = np.array([-1 if p[0] == 1.0 else (1 if p[2] == 1.0 else 0) for p in s4_probs])
    all_predictions["4_TRADE_FLOW_IMBALANCE"] = s4_probs
    all_discrete_preds["4_TRADE_FLOW_IMBALANCE"] = s4_discrete

    # --------------------------------------------------------------------------
    # STRATEGY 5: LOGISTIC REGRESSION
    # --------------------------------------------------------------------------
    lr_model = LogisticRegressionBaseline(
        solver=cfg.models.baseline.solver,
        max_iter=cfg.models.baseline.max_iter,
        C=cfg.models.baseline.C,
        class_weight=cfg.models.baseline.class_weight,
        random_state=cfg.models.baseline.random_state,
    )
    lr_model.fit(X_train, y_train)
    s5_probs = lr_model.predict_proba(X_test)
    s5_discrete = lr_model.predict(X_test)
    all_predictions["5_LOGISTIC_REGRESSION"] = s5_probs
    all_discrete_preds["5_LOGISTIC_REGRESSION"] = s5_discrete

    # --------------------------------------------------------------------------
    # STRATEGY 6: CATBOOST PRIMARY MODEL
    # --------------------------------------------------------------------------
    cb_model = CatBoostMicrostructureModel(
        iterations=cfg.models.primary.iterations,
        learning_rate=cfg.models.primary.learning_rate,
        depth=cfg.models.primary.depth,
        random_seed=cfg.models.primary.random_seed,
        verbose=False,
    )
    cb_model.fit(X_train, y_train, eval_set=(X_val, y_val) if len(X_val) > 0 else None)
    s6_probs = cb_model.predict_proba(X_test)
    s6_discrete = cb_model.predict(X_test)
    all_predictions["6_CATBOOST"] = s6_probs
    all_discrete_preds["6_CATBOOST"] = s6_discrete

    # --------------------------------------------------------------------------
    # EXECUTION SIMULATION ACROSS ALL 6 STRATEGIES
    # --------------------------------------------------------------------------
    for strat_name, probs in all_predictions.items():
        discrete_p = all_discrete_preds[strat_name]
        up_count = int(np.sum(discrete_p == 1))
        flat_count = int(np.sum(discrete_p == 0))
        down_count = int(np.sum(discrete_p == -1))

        # Run identical backtest
        bt = CostAwareTakerBacktester(**backtester_params)
        bt_res = bt.run_backtest(test_df, probs)

        if not bt_res.trade_log.empty:
            for _, tr_row in bt_res.trade_log.iterrows():
                tr_dict = tr_row.to_dict()
                tr_dict["strategy"] = strat_name
                all_trade_records.append(tr_dict)

        strat_summary = {
            "strategy_name": strat_name,
            "total_predictions": n_test_samples,
            "up_predictions": up_count,
            "flat_predictions": flat_count,
            "down_predictions": down_count,
            "trades_executed": bt_res.metrics.total_trades,
            "final_equity": round(bt_res.metrics.final_capital, 4),
            "net_pnl": round(bt_res.metrics.net_pnl, 4),
            "return_pct": round(bt_res.metrics.return_pct, 4),
            "total_fees_paid": round(bt_res.metrics.total_fees_paid, 6),
        }
        strategy_results.append(strat_summary)

    # --------------------------------------------------------------------------
    # SAVE ARTIFACTS
    # --------------------------------------------------------------------------
    # 1. Raw Predictions CSV
    pred_df_rows = []
    for i in range(n_test_samples):
        row = {
            "index": i,
            "timestamp": int(test_timestamps[i]),
            "timestamp_utc": pd.to_datetime(test_timestamps[i], unit="ms", utc=True).isoformat(),
            "actual_label": int(y_test.iloc[i]),
        }
        for strat_name in all_predictions.keys():
            probs = all_predictions[strat_name][i]
            disc = int(all_discrete_preds[strat_name][i])
            row[f"{strat_name}_p_down"] = round(float(probs[0]), 4)
            row[f"{strat_name}_p_flat"] = round(float(probs[1]), 4)
            row[f"{strat_name}_p_up"] = round(float(probs[2]), 4)
            row[f"{strat_name}_pred_class"] = disc
        pred_df_rows.append(row)

    df_raw_preds = pd.DataFrame(pred_df_rows)
    raw_preds_path = PROJECT_ROOT / "results/tables/experiment_1_raw_predictions.csv"
    df_raw_preds.to_csv(raw_preds_path, index=False)

    # 2. Raw Trades CSV
    df_raw_trades = pd.DataFrame(all_trade_records)
    raw_trades_path = PROJECT_ROOT / "results/tables/experiment_1_raw_trades.csv"
    df_raw_trades.to_csv(raw_trades_path, index=False)

    # 3. Summary JSON
    manifest_data = {
        "experiment_id": "EXP-001-CONTROLLED-BENCHMARK",
        "dataset": "BTCUSDT_microstructure_dataset_v1.0.0",
        "dataset_start_utc": "2023-11-14T22:13:20.992000+00:00",
        "dataset_end_utc": "2023-11-14T22:21:41.000000+00:00",
        "test_start_utc": "2023-11-14T22:20:31.990000+00:00",
        "test_end_utc": "2023-11-14T22:21:41.000000+00:00",
        "test_samples": n_test_samples,
        "strategies_evaluated": strategy_results,
    }
    summary_path = PROJECT_ROOT / "results/tables/experiment_1_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

    logger.info("Experiment 1 complete. Artifacts saved successfully.")
    return manifest_data


if __name__ == "__main__":
    run_experiment_1()
