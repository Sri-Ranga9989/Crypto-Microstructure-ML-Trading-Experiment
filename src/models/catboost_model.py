"""Multiclass CatBoost Primary Model for Market Microstructure Classification.

Provides:
1. Non-linear gradient boosted decision tree ensemble with MultiClass cross-entropy objective.
2. Calibrated probability estimation: P(DOWN), P(FLAT), P(UP).
3. Early stopping on validation partition to prevent overfitting.
4. Feature importance extraction (MDI).
5. Standardized classification evaluation contracts.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)

from src.models.baseline import ModelEvaluationResult


class CatBoostMicrostructureModel:
    """
    Multiclass CatBoost classifier wrapper for cryptocurrency microstructure predictions.
    """

    CLASS_LABELS = [-1, 0, 1]
    CLASS_NAMES = ["DOWN", "FLAT", "UP"]

    def __init__(
        self,
        iterations: int = 500,
        learning_rate: float = 0.03,
        depth: int = 6,
        loss_function: str = "MultiClass",
        eval_metric: str = "MultiClass",
        random_seed: int = 42,
        early_stopping_rounds: int = 50,
        verbose: Union[int, bool] = False,
    ):
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.loss_function = loss_function
        self.eval_metric = eval_metric
        self.random_seed = random_seed
        self.early_stopping_rounds = early_stopping_rounds
        self.verbose = verbose

        self.model = CatBoostClassifier(
            iterations=self.iterations,
            learning_rate=self.learning_rate,
            depth=self.depth,
            loss_function=self.loss_function,
            eval_metric=self.eval_metric,
            random_seed=self.random_seed,
            early_stopping_rounds=self.early_stopping_rounds,
            verbose=self.verbose,
            allow_writing_files=False,
        )
        self.is_fitted = False
        self.feature_names: List[str] = []

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: Union[pd.Series, np.ndarray],
        eval_set: Optional[Tuple[pd.DataFrame, Union[pd.Series, np.ndarray]]] = None,
    ) -> "CatBoostMicrostructureModel":
        """
        Fit CatBoost classifier strictly on training set, with optional validation eval_set for early stopping.
        """
        self.feature_names = list(X_train.columns)
        y_train_arr = np.asarray(y_train, dtype=int)

        # Validate classes
        for c in np.unique(y_train_arr):
            if c not in self.CLASS_LABELS:
                raise ValueError(f"Invalid label class '{c}'. Expected {-1, 0, 1}")

        catboost_eval_set = None
        if eval_set is not None:
            X_val, y_val = eval_set
            catboost_eval_set = (X_val[self.feature_names].values, np.asarray(y_val, dtype=int))

        self.model.fit(
            X_train[self.feature_names].values,
            y_train_arr,
            eval_set=catboost_eval_set,
            use_best_model=True if eval_set is not None else False,
        )
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict discrete classes {-1, 0, 1}.
        """
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        raw_preds = self.model.predict(X[self.feature_names].values)
        return np.asarray(raw_preds, dtype=int).ravel()

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict class probabilities aligned strictly to [P(DOWN), P(FLAT), P(UP)].
        
        Returns:
            np.ndarray of shape (N, 3).
        """
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")

        raw_probs = self.model.predict_proba(X[self.feature_names].values)
        model_classes = list(self.model.classes_)

        n_samples = len(X)
        aligned_probs = np.zeros((n_samples, 3), dtype=np.float64)
        for target_idx, target_cls in enumerate(self.CLASS_LABELS):
            if target_cls in model_classes:
                src_idx = model_classes.index(target_cls)
                aligned_probs[:, target_idx] = raw_probs[:, src_idx]

        row_sums = aligned_probs.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        aligned_probs = aligned_probs / row_sums

        return aligned_probs

    def get_feature_importance(self) -> pd.DataFrame:
        """Return ranked feature importances."""
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted.")
        importances = self.model.get_feature_importance()
        df_imp = pd.DataFrame({
            "feature": self.feature_names,
            "importance": importances,
        }).sort_values("importance", ascending=False).reset_index(drop=True)
        return df_imp

    def evaluate(
        self,
        X: pd.DataFrame,
        y: Union[pd.Series, np.ndarray],
        partition_name: str = "VALIDATION",
    ) -> ModelEvaluationResult:
        """
        Compute standard classification performance metrics and confusion matrix.
        """
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted.")

        y_true = np.asarray(y, dtype=int)
        y_pred = self.predict(X)
        probs = self.predict_proba(X)

        acc = float(accuracy_score(y_true, y_pred))
        b_acc = float(balanced_accuracy_score(y_true, y_pred))
        prec_macro = float(precision_score(y_true, y_pred, labels=self.CLASS_LABELS, average="macro", zero_division=0))
        rec_macro = float(recall_score(y_true, y_pred, labels=self.CLASS_LABELS, average="macro", zero_division=0))
        f1_m = float(f1_score(y_true, y_pred, labels=self.CLASS_LABELS, average="macro", zero_division=0))
        f1_w = float(f1_score(y_true, y_pred, labels=self.CLASS_LABELS, average="weighted", zero_division=0))

        try:
            ll = float(log_loss(y_true, probs, labels=self.CLASS_LABELS))
        except Exception:
            ll = float("nan")

        cm = confusion_matrix(y_true, y_pred, labels=self.CLASS_LABELS).tolist()
        report_dict = classification_report(
            y_true, y_pred, labels=self.CLASS_LABELS, target_names=self.CLASS_NAMES, output_dict=True, zero_division=0
        )

        mean_probs = {
            "P_DOWN": float(np.mean(probs[:, 0])),
            "P_FLAT": float(np.mean(probs[:, 1])),
            "P_UP": float(np.mean(probs[:, 2])),
        }

        return ModelEvaluationResult(
            partition_name=partition_name,
            sample_count=len(y_true),
            accuracy=round(acc, 4),
            balanced_accuracy=round(b_acc, 4),
            precision_macro=round(prec_macro, 4),
            recall_macro=round(rec_macro, 4),
            f1_macro=round(f1_m, 4),
            f1_weighted=round(f1_w, 4),
            log_loss_val=round(ll, 4),
            confusion_matrix=cm,
            classes=self.CLASS_LABELS,
            class_names=self.CLASS_NAMES,
            classification_report_dict=report_dict,
            mean_probabilities=mean_probs,
        )
