from __future__ import annotations

import dataclasses
import typing as t

import numpy as np
import numpy.typing as npt
from sklearn.metrics import accuracy_score
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import cohen_kappa_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score
from sklearn.metrics import log_loss
from sklearn.metrics import matthews_corrcoef
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics import top_k_accuracy_score
import typing_extensions as te

MetricsSpec: t.TypeAlias = t.Literal[
    "Acc",
    "BAcc",
    "MaP",
    "MiP",
    "WP",
    "MaR",
    "MiR",
    "WR",
    "MaF1",
    "MiF1",
    "WF1",
    "MaF2",
    "MaF05",
    "MCC",
    "Kappa",
    "LogLoss",
    "MaAUC",
    "MiAUC",
    "WAUC",
    "OVOAUC",
    "GMean",
    "Top2Acc",
    "Top3Acc",
    "Top5Acc",
]


class MetricDict(te.TypedDict):
    """Metrics for imbalanced multi-class classification."""

    # Basic metrics
    Acc: float
    """Accuracy."""

    BAcc: float
    """Balanced Accuracy."""

    # Precision (per-class aggregations)
    MaP: float
    """Macro Precision."""

    MiP: float
    """Micro Precision."""

    WP: float
    """Weighted Precision."""

    # Recall (per-class aggregations)
    MaR: float
    """Macro Recall."""

    MiR: float
    """Micro Recall."""

    WR: float
    """Weighted Recall."""

    # F1 Score (per-class aggregations)
    MaF1: float
    """Macro F1 Score."""

    MiF1: float
    """Micro F1 Score."""

    WF1: float
    """Weighted F1 Score."""

    # F-beta scores
    MaF2: float
    """Macro F2 Score (beta=2, recall-weighted)."""

    MaF05: float
    """Macro F0.5 Score (beta=0.5, precision-weighted)."""

    # Correlation metrics
    MCC: float
    """Matthews Correlation Coefficient."""

    Kappa: float
    """Cohen's Kappa."""

    # Probabilistic metrics
    LogLoss: float
    """Log Loss (Cross-Entropy Loss)."""

    # ROC AUC variants
    MaAUC: float
    """Macro One-vs-Rest ROC AUC."""

    MiAUC: float
    """Micro One-vs-Rest ROC AUC (equivalent to overall AUC for
    binary)."""

    WAUC: float
    """Weighted One-vs-Rest ROC AUC."""

    OVOAUC: float
    """One-vs-One ROC AUC."""

    # Imbalanced-specific metrics
    GMean: float
    """Geometric Mean of class-wise recalls."""

    # Top-k accuracy
    Top2Acc: float
    """Top-2 Accuracy."""

    Top3Acc: float
    """Top-3 Accuracy."""

    Top5Acc: float
    """Top-5 Accuracy."""


def geometric_mean_score(
    y_true: npt.NDArray[np.int_],
    y_pred: npt.NDArray[np.int_],
) -> float:
    """Compute Geometric Mean of class-wise recalls.

    G-Mean is particularly useful for imbalanced classification as it
    balances the performance across all classes.

    Args:
        y_true: Ground truth labels, shape (n_samples,).
        y_pred: Predicted labels, shape (n_samples,).

    Returns:
        Geometric mean of per-class recall scores.
    """
    cm = confusion_matrix(y_true, y_pred)
    # Per-class recall (sensitivity)
    per_class_recall = np.diag(cm) / (cm.sum(axis=1) + 1e-10)
    # Handle zero recalls
    per_class_recall = np.clip(per_class_recall, 1e-10, 1.0)
    return float(np.power(np.prod(per_class_recall), 1.0 / len(per_class_recall)))


def _safe_top_k_accuracy(
    y_true: npt.NDArray[np.int_],
    y_scores: npt.NDArray[np.float32],
    k: int,
) -> float:
    """Compute top-k accuracy, returning NaN if k exceeds number of
    classes."""
    n_classes = y_scores.shape[1]
    if k > n_classes:
        return float("nan")
    return float(top_k_accuracy_score(y_true, y_scores, k=k))


def _safe_roc_auc(
    y_true: npt.NDArray[np.int_],
    y_scores: npt.NDArray[np.float32],
    *,
    multi_class: str,
    average: t.Optional[str],
) -> float:
    """Compute ROC AUC with error handling for edge cases."""
    try:
        return float(
            roc_auc_score(
                y_true,
                y_scores,
                multi_class=multi_class,
                average=average,
            )
        )
    except ValueError:
        # Can occur if a class is missing in y_true
        return float("nan")


def fbeta_score(
    y_true: npt.NDArray[np.int_],
    y_pred: npt.NDArray[np.int_],
    beta: float,
    average: str = "macro",
) -> float:
    """Compute F-beta score.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        beta: Weight of recall in the combined score.
        average: Averaging strategy ('macro', 'micro', 'weighted').

    Returns:
        F-beta score.
    """
    from sklearn.metrics import fbeta_score as sklearn_fbeta

    return float(sklearn_fbeta(y_true, y_pred, beta=beta, average=average, zero_division=0.0))


@dataclasses.dataclass
class Metric:
    """Metrics container for imbalanced multi-class classification.

    Attributes:
        Acc: Accuracy.
        BAcc: Balanced Accuracy.
        MaP: Macro Precision.
        MiP:  Micro Precision.
        WP: Weighted Precision.
        MaR: Macro Recall.
        MiR:  Micro Recall.
        WR: Weighted Recall.
        MaF1: Macro F1 Score.
        MiF1: Micro F1 Score.
        WF1: Weighted F1 Score.
        MaF2: Macro F2 Score.
        MaF05: Macro F0.5 Score.
        MCC: Matthews Correlation Coefficient.
        Kappa: Cohen's Kappa.
        LogLoss: Log Loss.
        MaAUC: Macro One-vs-Rest ROC AUC.
        MiAUC: Micro One-vs-Rest ROC AUC.
        WAUC: Weighted One-vs-Rest ROC AUC.
        OVOAUC: One-vs-One ROC AUC.
        GMean: Geometric Mean.
        Top2Acc: Top-2 Accuracy.
        Top3Acc: Top-3 Accuracy.
        Top5Acc: Top-5 Accuracy.
    """

    # Basic
    Acc: float
    BAcc: float

    # Precision
    MaP: float
    MiP: float
    WP: float

    # Recall
    MaR: float
    MiR: float
    WR: float

    # F1
    MaF1: float
    MiF1: float
    WF1: float

    # F-beta
    MaF2: float
    MaF05: float

    # Correlation
    MCC: float
    Kappa: float

    # Probabilistic
    LogLoss: float

    # AUC
    MaAUC: float
    MiAUC: float
    WAUC: float
    OVOAUC: float

    # Imbalanced
    GMean: float

    # Top-k
    Top2Acc: float
    Top3Acc: float
    Top5Acc: float

    @classmethod
    def from_preds(
        cls,
        *,
        y_true: npt.NDArray[np.int_],
        y_scores: npt.NDArray[np.float32],
        y_pred: npt.NDArray[np.int_],
    ) -> Metric:
        """Compute all metrics from predictions.

        Args:
            y_true: Ground truth labels, shape (n_samples,).
            y_scores: Predicted probabilities, shape (n_samples, n_classes).
            y_pred: Predicted labels, shape (n_samples,).

        Returns:
            Metric instance with all computed metrics.
        """
        # Basic metrics
        acc = accuracy_score(y_true, y_pred)
        bacc = balanced_accuracy_score(y_true, y_pred)

        # Precision
        ma_p = precision_score(y_true, y_pred, average="macro", zero_division=0.0)
        mi_p = precision_score(y_true, y_pred, average="micro", zero_division=0.0)
        w_p = precision_score(y_true, y_pred, average="weighted", zero_division=0.0)

        # Recall
        ma_r = recall_score(y_true, y_pred, average="macro", zero_division=0.0)
        mi_r = recall_score(y_true, y_pred, average="micro", zero_division=0.0)
        w_r = recall_score(y_true, y_pred, average="weighted", zero_division=0.0)

        # F1 Score
        ma_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0.0)
        mi_f1 = f1_score(y_true, y_pred, average="micro", zero_division=0.0)
        w_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0.0)

        # F-beta scores
        ma_f2 = fbeta_score(y_true, y_pred, beta=2.0, average="macro")
        ma_f05 = fbeta_score(y_true, y_pred, beta=0.5, average="macro")

        # Correlation metrics
        mcc = matthews_corrcoef(y_true, y_pred)
        kappa = cohen_kappa_score(y_true, y_pred)

        # Probabilistic metrics
        logloss = log_loss(y_true, y_scores)

        # ROC AUC (One-vs-Rest)
        ma_auc = _safe_roc_auc(y_true, y_scores, multi_class="ovr", average="macro")
        mi_auc = _safe_roc_auc(y_true, y_scores, multi_class="ovr", average="weighted")
        w_auc = _safe_roc_auc(y_true, y_scores, multi_class="ovr", average="weighted")

        # ROC AUC (One-vs-One)
        ovo_auc = _safe_roc_auc(y_true, y_scores, multi_class="ovo", average="macro")

        # Geometric Mean
        gmean = geometric_mean_score(y_true, y_pred)

        # Top-k Accuracy
        top2_acc = _safe_top_k_accuracy(y_true, y_scores, k=2)
        top3_acc = _safe_top_k_accuracy(y_true, y_scores, k=3)
        top5_acc = _safe_top_k_accuracy(y_true, y_scores, k=5)

        return cls(
            Acc=acc,
            BAcc=bacc,
            MaP=ma_p,
            MiP=mi_p,
            WP=w_p,
            MaR=ma_r,
            MiR=mi_r,
            WR=w_r,
            MaF1=ma_f1,
            MiF1=mi_f1,
            WF1=w_f1,
            MaF2=ma_f2,
            MaF05=ma_f05,
            MCC=mcc,
            Kappa=kappa,
            LogLoss=logloss,
            MaAUC=ma_auc,
            MiAUC=mi_auc,
            WAUC=w_auc,
            OVOAUC=ovo_auc,
            GMean=gmean,
            Top2Acc=top2_acc,
            Top3Acc=top3_acc,
            Top5Acc=top5_acc,
        )

    def as_dict(self) -> MetricDict:
        """Convert to dictionary representation.

        Returns:
            MetricDict with all metric values.
        """
        return {
            "Acc": self.Acc,
            "BAcc": self.BAcc,
            "MaP": self.MaP,
            "MiP": self.MiP,
            "WP": self.WP,
            "MaR": self.MaR,
            "MiR": self.MiR,
            "WR": self.WR,
            "MaF1": self.MaF1,
            "MiF1": self.MiF1,
            "WF1": self.WF1,
            "MaF2": self.MaF2,
            "MaF05": self.MaF05,
            "MCC": self.MCC,
            "Kappa": self.Kappa,
            "LogLoss": self.LogLoss,
            "MaAUC": self.MaAUC,
            "MiAUC": self.MiAUC,
            "WAUC": self.WAUC,
            "OVOAUC": self.OVOAUC,
            "GMean": self.GMean,
            "Top2Acc": self.Top2Acc,
            "Top3Acc": self.Top3Acc,
            "Top5Acc": self.Top5Acc,
        }
