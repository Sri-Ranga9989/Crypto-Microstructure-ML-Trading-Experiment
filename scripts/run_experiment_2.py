"""Experiment 2: Prediction Horizon Sensitivity Analysis.

Investigates how prediction horizons (10s, 30s, 60s, 300s) impact:
1. Signal strength and predictive accuracy
2. Distribution of absolute future price movements
3. Expected value (Gross EV vs. Net EV)
4. Transaction-cost coverage
5. Trade execution viability
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.labels.target_generator import TargetGenerator
from src.models.baseline import LogisticRegressionBaseline
from src.models.catboost_model import CatBoostMicrostructureModel
from src.models.splitter import ChronologicalSplitter, ZeroLeakagePreprocessor
from src.risk.expected_value import DecisionThresholds, ExpectedValueEngine
from src.utils.logger import get_logger
from src.utils.seed import set_seed


def run_experiment_2() -> Tuple[pd.DataFrame, pd.DataFrame]:
    set_seed(42)
    logger = get_logger("experiment_2", log_dir=str(PROJECT_ROOT / "results/logs"), log_file="experiment_2.log")
    logger.info("Starting Controlled Research Experiment 2: Horizon Sensitivity.")

    cfg = load_config(PROJECT_ROOT / "config/experiment_1.yaml")
    df_feat = pd.read_parquet(PROJECT_ROOT / "data/features/microstructure_features.parquet")
    feature_cols = cfg.features.feature_names
    theta = cfg.targets.threshold_theta  # 0.0002 (2 bps)
    cost_hurdle_bps = 24.01

    horizons = [10, 30, 60, 300]
    target_stats_list = []
    horizon_results_list = []

    for h in horizons:
        logger.info(f"Processing horizon: {h} seconds...")
        ret_col = f"future_return_{h}s"
        lbl_col = f"target_label_{h}s"

        # 1. Compute causal future return & ternary label
        f_ret = TargetGenerator.compute_future_return(df_feat["mid_price"].values, h)
        f_lbl = TargetGenerator.label_ternary_returns(f_ret, theta)

        df_h = df_feat.copy()
        df_h[ret_col] = f_ret
        df_h[lbl_col] = f_lbl

        # Target move statistics across full valid series
        valid_mask = ~np.isnan(f_ret)
        valid_ret = f_ret[valid_mask]
        abs_ret_bps = np.abs(valid_ret) * 10000.0

        med_move = float(np.median(abs_ret_bps)) if len(abs_ret_bps) > 0 else 0.0
        p90_move = float(np.percentile(abs_ret_bps, 90)) if len(abs_ret_bps) > 0 else 0.0
        p95_move = float(np.percentile(abs_ret_bps, 95)) if len(abs_ret_bps) > 0 else 0.0
        cost_cov_med = round(med_move / cost_hurdle_bps, 3)
        cost_cov_p95 = round(p95_move / cost_hurdle_bps, 3)

        target_stats_list.append({
            "horizon_sec": h,
            "valid_samples": int(len(valid_ret)),
            "median_abs_move_bps": round(med_move, 2),
            "p90_move_bps": round(p90_move, 2),
            "p95_move_bps": round(p95_move, 2),
            "cost_hurdle_bps": cost_hurdle_bps,
            "cost_coverage_ratio_median": cost_cov_med,
            "cost_coverage_ratio_p95": cost_cov_p95,
            "economic_coverage_status": "SUFFICIENT" if med_move >= cost_hurdle_bps else ("MARGINAL" if p95_move >= cost_hurdle_bps else "DEFICIENT"),
        })

        # 2. Chronological Splitting with horizon-aware purge gap
        valid_df = df_h.dropna(subset=[ret_col, lbl_col]).reset_index(drop=True)
        purge_gap = min(h, 30)
        splitter = ChronologicalSplitter(
            train_ratio=0.60,
            val_ratio=0.20,
            test_ratio=0.20,
            purge_window_bars=purge_gap,
        )
        train_df, val_df, test_df, manifest = splitter.split(valid_df, feature_cols, [lbl_col])

        # 3. Scaler fitted strictly on train
        preprocessor = ZeroLeakagePreprocessor(scaler_type="StandardScaler")
        X_train = preprocessor.fit_transform(train_df[feature_cols])
        X_val = preprocessor.transform(val_df[feature_cols])
        X_test = preprocessor.transform(test_df[feature_cols])

        y_train = train_df[lbl_col].values
        y_val = val_df[lbl_col].values
        y_test = test_df[lbl_col].values

        n_test = len(y_test)

        # 4. Expected Value Engine
        thresholds = DecisionThresholds(min_net_ev=0.0001, min_win_prob=0.35, default_target_return=theta)
        ev_engine = ExpectedValueEngine(thresholds=thresholds, taker_fee_bps=10.0, fixed_slippage_bps=2.0)

        # Model 1: Logistic Regression
        lr = LogisticRegressionBaseline(
            solver=cfg.models.baseline.solver,
            max_iter=cfg.models.baseline.max_iter,
            C=cfg.models.baseline.C,
            class_weight=cfg.models.baseline.class_weight,
            random_state=cfg.models.baseline.random_state,
        )
        lr.fit(X_train, y_train)
        lr_probs = lr.predict_proba(X_test)
        lr_preds = lr.predict(X_test)
        lr_acc = float(accuracy_score(y_test, lr_preds))

        lr_approved = 0
        lr_gross_evs = []
        lr_costs = []
        lr_net_evs = []
        for t in range(n_test):
            row = test_df.iloc[t]
            p_d, p_f, p_u = lr_probs[t, 0], lr_probs[t, 1], lr_probs[t, 2]
            ev_m = ev_engine.evaluate_candidate_trade(
                p_d, p_f, p_u,
                spread_pct=float(row["spread_pct"]),
                rolling_volatility=float(row["rolling_volatility"]),
            )
            lr_gross_evs.append(ev_m.gross_ev * 10000.0)
            lr_costs.append(ev_m.total_cost * 10000.0)
            lr_net_evs.append(ev_m.net_ev * 10000.0)
            if ev_m.trade_approved:
                lr_approved += 1

        horizon_results_list.append({
            "horizon_sec": h,
            "model": "LogisticRegression",
            "test_samples": n_test,
            "accuracy": round(lr_acc, 4),
            "mean_p_up": round(float(np.mean(lr_probs[:, 2])), 4),
            "mean_p_flat": round(float(np.mean(lr_probs[:, 1])), 4),
            "mean_p_down": round(float(np.mean(lr_probs[:, 0])), 4),
            "mean_gross_ev_bps": round(float(np.mean(lr_gross_evs)), 2),
            "mean_cost_bps": round(float(np.mean(lr_costs)), 2),
            "mean_net_ev_bps": round(float(np.mean(lr_net_evs)), 2),
            "approved_trades": lr_approved,
        })

        # Model 2: CatBoost
        cb = CatBoostMicrostructureModel(
            iterations=cfg.models.primary.iterations,
            learning_rate=cfg.models.primary.learning_rate,
            depth=cfg.models.primary.depth,
            random_seed=cfg.models.primary.random_seed,
            verbose=False,
        )
        cb.fit(X_train, y_train, eval_set=(X_val, y_val) if len(X_val) > 0 else None)
        cb_probs = cb.predict_proba(X_test)
        cb_preds = cb.predict(X_test)
        cb_acc = float(accuracy_score(y_test, cb_preds))

        cb_approved = 0
        cb_gross_evs = []
        cb_costs = []
        cb_net_evs = []
        for t in range(n_test):
            row = test_df.iloc[t]
            p_d, p_f, p_u = cb_probs[t, 0], cb_probs[t, 1], cb_probs[t, 2]
            ev_m = ev_engine.evaluate_candidate_trade(
                p_d, p_f, p_u,
                spread_pct=float(row["spread_pct"]),
                rolling_volatility=float(row["rolling_volatility"]),
            )
            cb_gross_evs.append(ev_m.gross_ev * 10000.0)
            cb_costs.append(ev_m.total_cost * 10000.0)
            cb_net_evs.append(ev_m.net_ev * 10000.0)
            if ev_m.trade_approved:
                cb_approved += 1

        horizon_results_list.append({
            "horizon_sec": h,
            "model": "CatBoost",
            "test_samples": n_test,
            "accuracy": round(cb_acc, 4),
            "mean_p_up": round(float(np.mean(cb_probs[:, 2])), 4),
            "mean_p_flat": round(float(np.mean(cb_probs[:, 1])), 4),
            "mean_p_down": round(float(np.mean(cb_probs[:, 0])), 4),
            "mean_gross_ev_bps": round(float(np.mean(cb_gross_evs)), 2),
            "mean_cost_bps": round(float(np.mean(cb_costs)), 2),
            "mean_net_ev_bps": round(float(np.mean(cb_net_evs)), 2),
            "approved_trades": cb_approved,
        })

    df_target_stats = pd.DataFrame(target_stats_list)
    df_horizon_results = pd.DataFrame(horizon_results_list)

    # Save tables
    tables_dir = PROJECT_ROOT / "results/tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    df_target_stats.to_csv(tables_dir / "experiment_2_target_statistics.csv", index=False)
    df_horizon_results.to_csv(tables_dir / "experiment_2_horizon_results.csv", index=False)

    logger.info("Experiment 2 execution completed successfully.")
    return df_target_stats, df_horizon_results


if __name__ == "__main__":
    df_stats, df_res = run_experiment_2()
    print("\n=== TARGET MOVE STATISTICS ===")
    print(df_stats.to_string(index=False))
    print("\n=== HORIZON MODEL & EV SENSITIVITY RESULTS ===")
    print(df_res.to_string(index=False))
