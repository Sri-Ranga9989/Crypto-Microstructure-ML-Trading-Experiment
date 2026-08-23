"""Multiclass Logistic Regression Statistical Baseline Model.

Provides:
1. Multiclass Logistic Regression model training on normalized microstructure features.
2. Probability estimation: P(DOWN), P(FLAT), P(UP).
3. Standardized evaluation metrics (Accuracy, Balanced Accuracy, Precision, Recall, F1, Confusion Matrix, LogLoss).
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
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


@dataclass
class ModelEvaluationResult:
    """Comprehensive performance metrics for multiclass classification."""
    partition_name: str
    sample_count: int
    accuracy: float
    balanced_accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    f1_weighted: float
    log_loss_val: float
    confusion_matrix: List[List[int]]
    classes: List[int]
    class_names: List[str]
    classification_report_dict: Dict[str, Any]
    mean_probabilities: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LogisticRegressionBaseline:
    """
    Multiclass Logistic Regression baseline wrapper for microstructure alpha classification.
    """

    CLASS_LABELS = [-1, 0, 1]
    CLASS_NAMES = ["DOWN", "FLAT", "UP"]

    def __init__(
        self,
        C: float = 1.0,
        solver: str = "lbfgs",
        max_iter: int = 1000,
        class_weight: Optional[str] = "balanced",
        random_state: int = 42,
    ):
        self.C = C
        self.solver = solver
        self.max_iter = max_iter
        self.class_weight = class_weight
        self.random_state = random_state

        self.model = LogisticRegression(
            C=self.C,
            solver=self.solver,
            max_iter=self.max_iter,
            class_weight=self.class_weight,
            random_state=self.random_state,
        )
        self.is_fitted = False
        self.feature_names: List[str] = []

    def fit(self, X_train: pd.DataFrame, y_train: Union[pd.Series, np.ndarray]) -> "LogisticRegressionBaseline":
        """
        Fit model strictly on training features and labels.
        """
        self.feature_names = list(X_train.columns)
        y_arr = np.asarray(y_train, dtype=int)
        
        # Verify classes are subset of {-1, 0, 1}
        unique_classes = np.unique(y_arr)
        for c in unique_classes:
            if c not in self.CLASS_LABELS:
                raise ValueError(f"Invalid label class '{c}'. Expected {-1, 0, 1}")

        self.model.fit(X_train.values, y_arr)
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict discrete classes {-1, 0, 1}.
        """
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        return self.model.predict(X[self.feature_names].values)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict class probabilities aligned to [P(DOWN), P(FLAT), P(UP)].
        
        Returns:
            np.ndarray of shape (N, 3).
        """
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")
        
        raw_probs = self.model.predict_proba(X[self.feature_names].values)
        model_classes = list(self.model.classes_)
        
        # Align raw_probs to standard [-1, 0, 1] order
        n_samples = len(X)
        aligned_probs = np.zeros((n_samples, 3), dtype=np.float64)
        for target_idx, target_cls in enumerate(self.CLASS_LABELS):
            if target_cls in model_classes:
                src_idx = model_classes.index(target_cls)
                aligned_probs[:, target_idx] = raw_probs[:, src_idx]

        # Normalize rows to sum strictly to 1.0
        row_sums = aligned_probs.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        aligned_probs = aligned_probs / row_sums

        return aligned_probs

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
