from __future__ import annotations

import pathlib
import typing as t

from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import seaborn as sns
from sklearn.metrics import auc
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import roc_curve
from sklearn.preprocessing import label_binarize

if t.TYPE_CHECKING:
    from .metrics import MetricDict


# Global Style Configuration
plt.rcParams.update({
    # Font settings
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    # Figure settings
    "figure. dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
    "figure.figsize": (8, 6),
    # Line settings
    "lines.linewidth": 1.5,
    "lines.markersize": 6,
    # Axes settings
    "axes.linewidth": 1.0,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    # Legend settings
    "legend.framealpha": 0.9,
    "legend.edgecolor": "0.8",
    "legend.fancybox": True,
    # Math text
    "mathtext.fontset": "stix",
})

# Set seaborn style
sns.set_palette("husl")


# Color Palettes
# Professional color palette for multi-class visualization
COLORS = [
    "#2E86AB",  # Steel Blue
    "#A23B72",  # Mulberry
    "#F18F01",  # Orange
    "#C73E1D",  # Vermillion
    "#3B1F2B",  # Dark Purple
    "#44AF69",  # Emerald
    "#FCAB10",  # Amber
    "#5C4D7D",  # Purple
    "#E84855",  # Red
    "#2D3047",  # Dark Blue
]

# Gradient colormap for heatmaps
CMAP_SEQUENTIAL = "Blues"
CMAP_DIVERGING = "RdBu_r"


def get_color_palette(n_colors: int) -> t.List[str]:
    """Get a color palette with the specified number of colors.

    Args:
        n_colors: Number of colors needed.

    Returns:
        List of hex color codes.
    """
    if n_colors <= len(COLORS):
        return COLORS[:n_colors]
    # Generate more colors using seaborn
    return [plt.cm.tab20(i / n_colors) for i in range(n_colors)]  # type: ignore


def save_figure(
    fig: Figure,
    path: t.Union[str, pathlib.Path],
    *,
    dpi: int = 300,
    transparent: bool = False,
) -> None:
    """Save figure to file.

    Args:
        fig:  Matplotlib figure to save.
        path: Output file path.
        dpi: Resolution in dots per inch.
        transparent: Whether to save with transparent background.
    """
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        path,
        dpi=dpi,
        bbox_inches="tight",
        transparent=transparent,
        facecolor="white" if not transparent else "none",
        edgecolor="none",
    )
    plt.close(fig)


def _add_watermark(ax: plt.Axes, text: str = "") -> None:
    """Add subtle watermark to axes (optional)."""
    if text:
        ax.text(
            0.99,
            0.01,
            text,
            transform=ax.transAxes,
            fontsize=8,
            color="gray",
            alpha=0.5,
            ha="right",
            va="bottom",
        )


# Fold/Round Metrics Visualization
def plot_fold_metrics(
    metrics_list: t.List[MetricDict],
    metric_name: str = "BAcc",
    *,
    title: t.Optional[str] = None,
    figsize: t.Tuple[float, float] = (10, 6),
) -> Figure:
    """Plot metric values across all folds.

    Args:
        metrics_list: List of metric dictionaries from each fold.
        metric_name: Name of the metric to plot.
        title: Optional custom title.
        figsize: Figure size in inches.

    Returns:
        Matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=figsize)

    values = [dict(m)[metric_name] for m in metrics_list]
    x = np.arange(len(values))

    # Bar plot
    bars = ax.bar(x, values, color=COLORS[0], alpha=0.8, edgecolor="white", linewidth=1.2)

    # Add value labels on bars
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.annotate(
            f"{val:.4f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # Mean line
    mean_val = float(np.mean(values))
    std_val = float(np.std(values))
    ax.axhline(y=mean_val, color=COLORS[1], linestyle="--", linewidth=2, label=f"Mean: {mean_val:.4f}")
    ax.fill_between(
        [-0.5, len(values) - 0.5],
        mean_val - std_val,
        mean_val + std_val,
        color=COLORS[1],
        alpha=0.1,
        label=f"Std: ±{std_val:.4f}",
    )

    ax.set_xlabel("Fold Index")
    ax.set_ylabel(metric_name)
    ax.set_title(title or f"{metric_name} Across Folds")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {i + 1}" for i in x], rotation=45, ha="right")
    ax.legend(loc="lower right")

    # Set y-axis limits with padding
    y_min = min(values) - std_val * 0.5
    y_max = max(values) + std_val * 0.5
    ax.set_ylim(max(0, y_min), min(1.0, y_max) if y_max <= 1.0 else y_max)

    fig.tight_layout()
    return fig


def plot_round_summary(
    round_means: t.List[MetricDict],
    *,
    metrics_to_plot: t.Optional[t.List[str]] = None,
    title: t.Optional[str] = None,
    figsize: t.Tuple[float, float] = (12, 6),
) -> Figure:
    """Plot summary of metrics across rounds.

    Args:
        round_means: List of mean metrics for each round.
        metrics_to_plot:  Specific metrics to plot (default: key metrics).
        title: Optional custom title.
        figsize: Figure size in inches.

    Returns:
        Matplotlib figure.
    """
    if metrics_to_plot is None:
        metrics_to_plot = ["Acc", "BAcc", "MaP", "MaR", "MaF1", "MCC"]

    # Filter to available metrics
    available_metrics = [m for m in metrics_to_plot if m in round_means[0]]

    fig, ax = plt.subplots(figsize=figsize)

    x = np.arange(len(round_means))
    width = 0.8 / len(available_metrics)
    colors = get_color_palette(len(available_metrics))

    for i, metric in enumerate(available_metrics):
        values = [dict(rm)[metric] for rm in round_means]
        offset = (i - len(available_metrics) / 2 + 0.5) * width
        _bars = ax.bar(
            x + offset,
            values,
            width,
            label=metric,
            color=colors[i],
            alpha=0.85,
            edgecolor="white",
            linewidth=0.8,
        )

    ax.set_xlabel("Round")
    ax.set_ylabel("Score")
    ax.set_title(title or "Metrics Summary by Round")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Round {i + 1}" for i in x])
    ax.legend(loc="upper right", ncol=min(3, len(available_metrics)))
    ax.set_ylim(0, 1.05)

    fig.tight_layout()
    return fig


def plot_metrics_comparison(
    metrics_list: t.List[MetricDict],
    *,
    metrics_to_plot: t.Optional[t.List[str]] = None,
    title: t.Optional[str] = None,
    figsize: t.Tuple[float, float] = (12, 8),
) -> Figure:
    """Plot comparison of all metrics as a grouped bar chart with error
    bars.

    Args:
        metrics_list: List of metric dictionaries.
        metrics_to_plot: Specific metrics to plot.
        title: Optional custom title.
        figsize: Figure size in inches.

    Returns:
        Matplotlib figure.
    """
    if metrics_to_plot is None:
        metrics_to_plot = [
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
            "MCC",
            "Kappa",
            "GMean",
        ]

    available_metrics = [m for m in metrics_to_plot if m in metrics_list[0]]

    # Compute means and stds
    means = [np.mean([dict(m)[metric] for m in metrics_list]) for metric in available_metrics]
    stds = [float(np.std([dict(m)[metric] for m in metrics_list])) for metric in available_metrics]

    fig, ax = plt.subplots(figsize=figsize)

    x = np.arange(len(available_metrics))
    colors = get_color_palette(len(available_metrics))

    bars = ax.bar(
        x,
        means,
        yerr=stds,
        capsize=4,
        color=colors,
        alpha=0.85,
        edgecolor="white",
        linewidth=1.2,
        error_kw={"elinewidth": 1.5, "capthick": 1.5},
    )

    # Add value labels
    for bar, mean, std in zip(bars, means, stds):
        height = bar.get_height()
        ax.annotate(
            f"{mean:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, height + std + 0.02),
            ha="center",
            va="bottom",
            fontsize=9,
            rotation=45,
        )

    ax.set_xlabel("Metric")
    ax.set_ylabel("Score")
    ax.set_title(title or "Metrics Comparison (Mean ± Std)")
    ax.set_xticks(x)
    ax.set_xticklabels(available_metrics, rotation=45, ha="right")
    ax.set_ylim(0, 1.15)

    fig.tight_layout()
    return fig


def plot_metrics_radar(
    metrics: MetricDict,
    *,
    metrics_to_plot: t.Optional[t.List[str]] = None,
    title: t.Optional[str] = None,
    figsize: t.Tuple[float, float] = (8, 8),
) -> Figure:
    """Plot metrics as a radar/spider chart.

    Args:
        metrics: Single metric dictionary.
        metrics_to_plot: Specific metrics to plot.
        title: Optional custom title.
        figsize: Figure size in inches.

    Returns:
        Matplotlib figure.
    """
    if metrics_to_plot is None:
        metrics_to_plot = ["Acc", "BAcc", "MaP", "MaR", "MaF1", "MCC", "Kappa", "GMean"]

    available_metrics = [m for m in metrics_to_plot if m in metrics]
    values = [dict(metrics)[m] for m in available_metrics]

    # Close the polygon
    values = [*values, values[0]]
    angles = np.linspace(0, 2 * np.pi, len(available_metrics), endpoint=False).tolist()
    angles = [*angles, angles[0]]

    fig, ax = plt.subplots(figsize=figsize, subplot_kw={"projection": "polar"})

    ax.plot(angles, values, "o-", linewidth=2, color=COLORS[0], markersize=8)
    ax.fill(angles, values, alpha=0.25, color=COLORS[0])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(available_metrics)
    ax.set_ylim(0, 1)
    ax.set_title(title or "Metrics Radar Chart", y=1.08)

    # Add value labels
    for angle, value in zip(angles[:-1], values[:-1]):
        ax.annotate(
            f"{value:.3f}",
            xy=(angle, value),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9,
        )

    fig.tight_layout()
    return fig


def plot_metrics_heatmap(
    metrics_list: t.List[MetricDict],
    *,
    metrics_to_plot: t.Optional[t.List[str]] = None,
    title: t.Optional[str] = None,
    figsize: t.Tuple[float, float] = (14, 8),
) -> Figure:
    """Plot metrics across folds as a heatmap.

    Args:
        metrics_list: List of metric dictionaries.
        metrics_to_plot:  Specific metrics to plot.
        title: Optional custom title.
        figsize: Figure size in inches.

    Returns:
        Matplotlib figure.
    """
    if metrics_to_plot is None:
        metrics_to_plot = list(metrics_list[0].keys())

    # Filter metrics (exclude those with NaN or very different scales)
    available_metrics = []
    for m in metrics_to_plot:
        values = [dict(metrics)[m] for metrics in metrics_list]
        if not any(np.isnan(v) for v in values):
            available_metrics.append(m)

    # Build data matrix
    data = np.array([[dict(metrics)[m] for m in available_metrics] for metrics in metrics_list])

    fig, ax = plt.subplots(figsize=figsize)

    # Create heatmap
    im = ax.imshow(data.T, cmap=CMAP_SEQUENTIAL, aspect="auto", vmin=0, vmax=1)

    # Add colorbar
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Score")

    # Set ticks
    ax.set_xticks(np.arange(len(metrics_list)))
    ax.set_xticklabels([f"Fold {i + 1}" for i in range(len(metrics_list))], rotation=45, ha="right")
    ax.set_yticks(np.arange(len(available_metrics)))
    ax.set_yticklabels(available_metrics)

    # Add text annotations
    for i in range(len(metrics_list)):
        for j in range(len(available_metrics)):
            value = data[i, j]
            text_color = "white" if value > 0.6 else "black"
            ax.text(i, j, f"{value:.3f}", ha="center", va="center", color=text_color, fontsize=8)

    ax.set_xlabel("Fold")
    ax.set_ylabel("Metric")
    ax.set_title(title or "Metrics Heatmap Across Folds")

    fig.tight_layout()
    return fig


# ROC Curve Visualization
def plot_roc_curve_binary(
    y_true: npt.NDArray[np.int_],
    y_scores: npt.NDArray[np.float32],
    *,
    title: t.Optional[str] = None,
    figsize: t.Tuple[float, float] = (8, 8),
) -> Figure:
    """Plot ROC curve for binary classification.

    Args:
        y_true: True labels (0 or 1).
        y_scores: Predicted probabilities for positive class.
        title: Optional custom title.
        figsize: Figure size in inches.

    Returns:
        Matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Compute ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    # Plot ROC curve
    ax.plot(fpr, tpr, color=COLORS[0], lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")

    # Plot diagonal
    ax.plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle="--", label="Random (AUC = 0.5)")

    # Fill under curve
    ax.fill_between(fpr, tpr, alpha=0.2, color=COLORS[0])

    # Mark optimal threshold (Youden's J)
    j_scores = tpr - fpr
    optimal_idx = np.argmax(j_scores)
    ax.scatter(
        fpr[optimal_idx],
        tpr[optimal_idx],
        marker="o",
        s=100,
        color=COLORS[1],
        zorder=5,
        label=f"Optimal (threshold={thresholds[optimal_idx]:.3f})",
    )

    ax.set_xlim((-0.02, 1.02))
    ax.set_ylim((-0.02, 1.02))
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title or "Receiver Operating Characteristic (ROC) Curve")
    ax.legend(loc="lower right")
    ax.set_aspect("equal")

    fig.tight_layout()
    return fig


def plot_roc_curve_multiclass(
    y_true: npt.NDArray[np.int_],
    y_scores: npt.NDArray[np.float32],
    *,
    class_names: t.Optional[t.List[str]] = None,
    title: t.Optional[str] = None,
    figsize: t.Tuple[float, float] = (10, 8),
) -> Figure:
    """Plot ROC curves for multi-class classification (One-vs-Rest).

    Args:
        y_true: True labels (integers).
        y_scores: Predicted probabilities, shape (n_samples, n_classes).
        class_names: Optional class names for legend.
        title: Optional custom title.
        figsize: Figure size in inches.

    Returns:
        Matplotlib figure.
    """
    n_classes = y_scores.shape[1]

    if class_names is None:
        class_names = [f"Class {i}" for i in range(n_classes)]

    # Binarize labels
    y_true_bin = label_binarize(y_true, classes=np.arange(n_classes))

    fig, ax = plt.subplots(figsize=figsize)
    colors = get_color_palette(n_classes)

    # Compute ROC curve for each class
    all_fpr = []
    all_tpr = []
    all_auc = []

    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_scores[:, i])
        roc_auc = auc(fpr, tpr)
        all_fpr.append(fpr)
        all_tpr.append(tpr)
        all_auc.append(roc_auc)
        ax.plot(fpr, tpr, color=colors[i], lw=1.5, label=f"{class_names[i]} (AUC = {roc_auc:.3f})")

    # Compute macro-average ROC curve
    all_fpr_grid = np.linspace(0, 1, 100)
    mean_tpr = np.zeros_like(all_fpr_grid)
    for fpr, tpr in zip(all_fpr, all_tpr):
        mean_tpr += np.interp(all_fpr_grid, fpr, tpr)
    mean_tpr /= n_classes
    macro_auc = auc(all_fpr_grid, mean_tpr)

    ax.plot(
        all_fpr_grid,
        mean_tpr,
        color="navy",
        lw=2.5,
        linestyle="--",
        label=f"Macro-average (AUC = {macro_auc:.3f})",
    )

    # Plot diagonal
    ax.plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle=":", alpha=0.8)

    ax.set_xlim((-0.02, 1.02))
    ax.set_ylim((-0.02, 1.02))
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title or "Multi-class ROC Curves (One-vs-Rest)")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_aspect("equal")

    fig.tight_layout()
    return fig


# Precision-Recall Curve Visualization
def plot_pr_curve_binary(
    y_true: npt.NDArray[np.int_],
    y_scores: npt.NDArray[np.float32],
    *,
    title: t.Optional[str] = None,
    figsize: t.Tuple[float, float] = (8, 8),
) -> Figure:
    """Plot Precision-Recall curve for binary classification.

    Args:
        y_true: True labels (0 or 1).
        y_scores: Predicted probabilities for positive class.
        title: Optional custom title.
        figsize: Figure size in inches.

    Returns:
        Matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Compute PR curve
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    pr_auc = auc(recall, precision)

    # Baseline (random classifier)
    baseline = int(np.sum(y_true)) / len(y_true)

    # Plot PR curve
    ax.plot(recall, precision, color=COLORS[0], lw=2, label=f"PR curve (AP = {pr_auc:.4f})")
    ax.axhline(y=baseline, color="gray", linestyle="--", lw=1.5, label=f"Baseline (P = {baseline:.3f})")

    # Fill under curve
    ax.fill_between(recall, precision, alpha=0.2, color=COLORS[0])

    # Mark optimal threshold (F1)
    f1_scores = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-10)
    optimal_idx = np.argmax(f1_scores)
    ax.scatter(
        recall[optimal_idx],
        precision[optimal_idx],
        marker="o",
        s=100,
        color=COLORS[1],
        zorder=5,
        label=f"Best F1 (threshold={thresholds[optimal_idx]:.3f})",
    )

    ax.set_xlim((-0.02, 1.02))
    ax.set_ylim((-0.02, 1.02))
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title or "Precision-Recall Curve")
    ax.legend(loc="lower left")
    ax.set_aspect("equal")

    fig.tight_layout()
    return fig


def plot_pr_curve_multiclass(
    y_true: npt.NDArray[np.int_],
    y_scores: npt.NDArray[np.float32],
    *,
    class_names: t.Optional[t.List[str]] = None,
    title: t.Optional[str] = None,
    figsize: t.Tuple[float, float] = (10, 8),
) -> Figure:
    """Plot Precision-Recall curves for multi-class classification.

    Args:
        y_true: True labels (integers).
        y_scores: Predicted probabilities, shape (n_samples, n_classes).
        class_names: Optional class names for legend.
        title: Optional custom title.
        figsize: Figure size in inches.

    Returns:
        Matplotlib figure.
    """
    n_classes = y_scores.shape[1]

    if class_names is None:
        class_names = [f"Class {i}" for i in range(n_classes)]

    # Binarize labels
    y_true_bin = label_binarize(y_true, classes=np.arange(n_classes))

    fig, ax = plt.subplots(figsize=figsize)
    colors = get_color_palette(n_classes)

    all_recall = []
    all_precision = []
    all_ap = []

    for i in range(n_classes):
        precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_scores[:, i])
        ap = auc(recall, precision)
        all_recall.append(recall)
        all_precision.append(precision)
        all_ap.append(ap)
        ax.plot(recall, precision, color=colors[i], lw=1.5, label=f"{class_names[i]} (AP = {ap:.3f})")

    # Compute mean AP
    mean_ap = np.mean(all_ap)
    ax.axhline(y=0, color="white", alpha=0)  # Invisible line for legend spacing
    ax.plot([], [], " ", label=f"Mean AP = {mean_ap:.3f}")

    ax.set_xlim((-0.02, 1.02))
    ax.set_ylim((-0.02, 1.02))
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title or "Multi-class Precision-Recall Curves")
    ax.legend(loc="lower left", fontsize=9)
    ax.set_aspect("equal")

    fig.tight_layout()
    return fig


# Confusion Matrix Visualization
def plot_confusion_matrix(
    y_true: npt.NDArray[np.int_],
    y_pred: npt.NDArray[np.int_],
    *,
    class_names: t.Optional[t.List[str]] = None,
    normalize: t.Optional[str] = None,
    title: t.Optional[str] = None,
    figsize: t.Optional[t.Tuple[float, float]] = None,
    cmap: str = "Blues",
) -> Figure:
    """Plot confusion matrix.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        class_names: Optional class names.
        normalize: Normalization mode ('true', 'pred', 'all', or None).
        title: Optional custom title.
        figsize: Figure size in inches (auto-calculated if None).
        cmap: Colormap name.

    Returns:
        Matplotlib figure.
    """
    from sklearn.metrics import confusion_matrix as compute_cm

    cm = compute_cm(y_true, y_pred)
    n_classes = cm.shape[0]

    if class_names is None:
        class_names = [f"Class {i}" for i in range(n_classes)]

    # Auto figure size based on number of classes
    if figsize is None:
        size = max(6, n_classes * 0.8)
        figsize = (size, size)

    fig, ax = plt.subplots(figsize=figsize)

    # Normalize if requested
    if normalize == "true":
        cm_display = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-10)
        title_suffix = " (Normalized by True)"
    elif normalize == "pred":
        cm_display = cm.astype(float) / (cm.sum(axis=0, keepdims=True) + 1e-10)
        title_suffix = " (Normalized by Predicted)"
    elif normalize == "all":
        cm_display = cm.astype(float) / (cm.sum() + 1e-10)
        title_suffix = " (Normalized)"
    else:
        cm_display = cm
        title_suffix = ""

    # Create heatmap
    im = ax.imshow(cm_display, interpolation="nearest", cmap=cmap)
    _cbar = fig.colorbar(im, ax=ax, shrink=0.8)

    # Add text annotations
    thresh = cm_display.max() / 2.0
    for i in range(n_classes):
        for j in range(n_classes):
            value = cm_display[i, j]
            text = f"{value:.1%}" if normalize else f"{value:d}"
            color = "white" if value > thresh else "black"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=10)

    ax.set_xticks(np.arange(n_classes))
    ax.set_yticks(np.arange(n_classes))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title((title or "Confusion Matrix") + title_suffix)

    fig.tight_layout()
    return fig


def plot_confusion_matrix_comparison(
    y_true: npt.NDArray[np.int_],
    y_pred: npt.NDArray[np.int_],
    *,
    class_names: t.Optional[t.List[str]] = None,
    title: t.Optional[str] = None,
    figsize: t.Tuple[float, float] = (16, 6),
) -> Figure:
    """Plot confusion matrix in multiple normalization modes side by
    side.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        class_names: Optional class names.
        title: Optional super title.
        figsize: Figure size in inches.

    Returns:
        Matplotlib figure.
    """
    from sklearn.metrics import confusion_matrix as compute_cm

    cm = compute_cm(y_true, y_pred)
    n_classes = cm.shape[0]

    if class_names is None:
        class_names = [f"Class {i}" for i in range(n_classes)]

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    normalizations = [
        (None, "Counts", "d"),
        ("true", "Recall (Row-normalized)", ".1%"),
        ("pred", "Precision (Col-normalized)", ".1%"),
    ]

    for ax, (norm, subtitle, _) in zip(axes, normalizations):
        if norm == "true":
            cm_display = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-10)
        elif norm == "pred":
            cm_display = cm.astype(float) / (cm.sum(axis=0, keepdims=True) + 1e-10)
        else:
            cm_display = cm.astype(float)

        im = ax.imshow(cm_display, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, shrink=0.6)

        # Add text
        thresh = cm_display.max() / 2.0
        for i in range(n_classes):
            for j in range(n_classes):
                value = cm_display[i, j]
                text = f"{value:.1%}" if norm else f"{int(value)}"
                color = "white" if value > thresh else "black"
                ax.text(j, i, text, ha="center", va="center", color=color, fontsize=9)

        ax.set_xticks(np.arange(n_classes))
        ax.set_yticks(np.arange(n_classes))
        ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=9)
        ax.set_yticklabels(class_names, fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(subtitle)

    if title:
        fig.suptitle(title, fontsize=14, y=1.02)

    fig.tight_layout()
    return fig


# Per-Class Metrics Visualization
def plot_per_class_metrics(
    y_true: npt.NDArray[np.int_],
    y_pred: npt.NDArray[np.int_],
    *,
    class_names: t.Optional[t.List[str]] = None,
    title: t.Optional[str] = None,
    figsize: t.Tuple[float, float] = (12, 6),
) -> Figure:
    """Plot precision, recall, and F1 for each class.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        class_names: Optional class names.
        title: Optional custom title.
        figsize: Figure size in inches.

    Returns:
        Matplotlib figure.
    """
    from sklearn.metrics import classification_report

    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

    # Extract per-class metrics
    classes = sorted([k for k in report if k.isdigit() or k.isnumeric()], key=int)
    n_classes = len(classes)

    if class_names is None:
        class_names = [f"Class {c}" for c in classes]

    precisions = [dict(report[c])["precision"] for c in classes]
    recalls = [dict(report[c])["recall"] for c in classes]
    f1_scores = [dict(report[c])["f1-score"] for c in classes]
    supports = [dict(report[c])["support"] for c in classes]

    fig, ax = plt.subplots(figsize=figsize)

    x = np.arange(n_classes)
    width = 0.25

    _bars1 = ax.bar(x - width, precisions, width, label="Precision", color=COLORS[0], alpha=0.85)
    _bars2 = ax.bar(x, recalls, width, label="Recall", color=COLORS[1], alpha=0.85)
    _bars3 = ax.bar(x + width, f1_scores, width, label="F1-Score", color=COLORS[2], alpha=0.85)

    # Add support as text
    for _, (xi, support) in enumerate(zip(x, supports)):
        ax.annotate(
            f"n={support}",
            xy=(xi, 1.02),
            ha="center",
            va="bottom",
            fontsize=8,
            color="gray",
        )

    ax.set_xlabel("Class")
    ax.set_ylabel("Score")
    ax.set_title(title or "Per-Class Precision, Recall, and F1-Score")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_ylim(0, 1.15)
    ax.legend(loc="upper right")

    fig.tight_layout()
    return fig


def plot_class_distribution(
    y: npt.NDArray[np.int_],
    *,
    class_names: t.Optional[t.List[str]] = None,
    title: t.Optional[str] = None,
    figsize: t.Tuple[float, float] = (10, 6),
    show_imbalance_ratio: bool = True,
) -> Figure:
    """Plot class distribution as bar chart.

    Args:
        y: Labels array.
        class_names: Optional class names.
        title: Optional custom title.
        figsize: Figure size in inches.
        show_imbalance_ratio: Whether to show imbalance ratio.

    Returns:
        Matplotlib figure.
    """
    classes, counts = np.unique(y, return_counts=True)
    n_classes = len(classes)

    if class_names is None:
        class_names = [f"Class {c}" for c in classes]

    fig, ax = plt.subplots(figsize=figsize)

    colors = get_color_palette(n_classes)
    bars = ax.bar(class_names, counts, color=colors, alpha=0.85, edgecolor="white", linewidth=1.2)

    # Add count labels
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax.annotate(
            f"{count: ,}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    # Add percentage labels
    total = sum(counts)
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        pct = count / total * 100
        ax.annotate(
            f"({pct:.1f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, height / 2),
            ha="center",
            va="center",
            fontsize=9,
            color="white",
            fontweight="bold",
        )

    ax.set_xlabel("Class")
    ax.set_ylabel("Count")

    # Compute imbalance ratio
    if show_imbalance_ratio:
        ir = max(counts) / min(counts)
        title_text = (title or "Class Distribution") + f" (IR = {ir:.2f})"
    else:
        title_text = title or "Class Distribution"

    ax.set_title(title_text)
    ax.set_xticklabels(class_names, rotation=45, ha="right")

    fig.tight_layout()
    return fig


# Calibration Curve
def plot_calibration_curve(
    y_true: npt.NDArray[np.int_],
    y_scores: npt.NDArray[np.float32],
    *,
    n_bins: int = 10,
    strategy: str = "uniform",
    title: t.Optional[str] = None,
    figsize: t.Tuple[float, float] = (10, 8),
) -> Figure:
    """Plot calibration curve (reliability diagram).

    Args:
        y_true: True labels (for binary, 0 or 1).
        y_scores: Predicted probabilities.
        n_bins: Number of bins for calibration.
        strategy: Binning strategy ('uniform' or 'quantile').
        title: Optional custom title.
        figsize: Figure size in inches.

    Returns:
        Matplotlib figure.
    """
    from sklearn.calibration import calibration_curve

    # Handle multi-class (use max probability)
    if y_scores.ndim == 2:
        # For multi-class, plot calibration for each class vs rest
        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # Left:  per-class calibration
        ax = axes[0]
        n_classes = y_scores.shape[1]
        colors = get_color_palette(n_classes)

        for i in range(min(n_classes, 5)):  # Limit to 5 classes for readability
            y_true_bin = (y_true == i).astype(int)
            prob_true, prob_pred = calibration_curve(y_true_bin, y_scores[:, i], n_bins=n_bins, strategy=strategy)
            ax.plot(prob_pred, prob_true, "s-", color=colors[i], label=f"Class {i}", markersize=6)

        ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.set_title("Per-Class Calibration")
        ax.legend(loc="lower right", fontsize=9)
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])

        # Right: histogram of predictions
        ax = axes[1]
        for i in range(min(n_classes, 5)):
            ax.hist(y_scores[:, i], bins=n_bins, alpha=0.5, label=f"Class {i}", color=colors[i])
        ax.set_xlabel("Predicted Probability")
        ax.set_ylabel("Count")
        ax.set_title("Prediction Distribution")
        ax.legend(loc="upper right", fontsize=9)

    else:
        # Binary case
        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # Left: calibration curve
        ax = axes[0]
        prob_true, prob_pred = calibration_curve(y_true, y_scores, n_bins=n_bins, strategy=strategy)

        ax.plot(prob_pred, prob_true, "s-", color=COLORS[0], label="Model", markersize=8, linewidth=2)
        ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
        ax.fill_between(prob_pred, prob_true, prob_pred, alpha=0.2, color=COLORS[0])

        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.set_title("Calibration Curve")
        ax.legend(loc="lower right")
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])

        # Right: histogram
        ax = axes[1]
        ax.hist(y_scores, bins=n_bins, color=COLORS[0], alpha=0.7, edgecolor="white")
        ax.set_xlabel("Predicted Probability")
        ax.set_ylabel("Count")
        ax.set_title("Prediction Distribution")

    if title:
        fig.suptitle(title, fontsize=14, y=1.02)

    fig.tight_layout()
    return fig


# Learning/Training Progress Curves
def plot_optimization_progress(
    iterations: t.List[int],
    scores: t.List[float],
    *,
    metric_name: str = "Score",
    title: t.Optional[str] = None,
    figsize: t.Tuple[float, float] = (10, 6),
) -> Figure:
    """Plot optimization progress over iterations.

    Args:
        iterations: List of iteration numbers.
        scores: List of scores at each iteration.
        metric_name: Name of the metric being optimized.
        title: Optional custom title.
        figsize: Figure size in inches.

    Returns:
        Matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(iterations, scores, "o-", color=COLORS[0], linewidth=2, markersize=6, label="Current")

    # Add running best
    running_best = np.maximum.accumulate(scores)
    ax.plot(iterations, running_best, "--", color=COLORS[1], linewidth=2, label="Best so far")
    ax.fill_between(iterations, scores, running_best, alpha=0.2, color=COLORS[1])

    # Mark best point
    best_idx = np.argmax(scores)
    ax.scatter(
        iterations[best_idx],
        scores[best_idx],
        s=150,
        color=COLORS[2],
        marker="*",
        zorder=5,
        label=f"Best: {scores[best_idx]:.4f}",
    )

    ax.set_xlabel("Iteration")
    ax.set_ylabel(metric_name)
    ax.set_title(title or f"Optimization Progress: {metric_name}")
    ax.legend(loc="lower right")

    fig.tight_layout()
    return fig


def plot_training_history(
    history: t.Dict[str, t.List[float]],
    *,
    title: t.Optional[str] = None,
    figsize: t.Tuple[float, float] = (12, 5),
) -> Figure:
    """Plot training history (loss and metrics over epochs).

    Args:
        history: Dictionary with metric names as keys and lists of values.
        title: Optional custom title.
        figsize: Figure size in inches.

    Returns:
        Matplotlib figure.
    """
    # Separate loss and other metrics
    loss_keys = [k for k in history if "loss" in k.lower()]
    metric_keys = [k for k in history if "loss" not in k.lower()]

    n_plots = (1 if loss_keys else 0) + (1 if metric_keys else 0)
    if n_plots == 0:
        n_plots = 1
        loss_keys = list(history.keys())

    fig, axes = plt.subplots(1, n_plots, figsize=figsize)
    if n_plots == 1:
        axes = [axes]

    plot_idx = 0

    # Plot losses
    if loss_keys:
        ax = axes[plot_idx]
        colors = get_color_palette(len(loss_keys))
        for i, key in enumerate(loss_keys):
            ax.plot(history[key], label=key, color=colors[i], linewidth=2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Training Loss")
        ax.legend()
        plot_idx += 1

    # Plot metrics
    if metric_keys and plot_idx < len(axes):
        ax = axes[plot_idx]
        colors = get_color_palette(len(metric_keys))
        for i, key in enumerate(metric_keys):
            ax.plot(history[key], label=key, color=colors[i], linewidth=2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Score")
        ax.set_title("Training Metrics")
        ax.legend()

    if title:
        fig.suptitle(title, fontsize=14, y=1.02)

    fig.tight_layout()
    return fig


# Combined Visualization Functions
def plot_evaluation_summary(
    y_true: npt.NDArray[np.int_],
    y_pred: npt.NDArray[np.int_],
    y_scores: npt.NDArray[np.float32],
    metrics: MetricDict,
    *,
    class_names: t.Optional[t.List[str]] = None,
    title: t.Optional[str] = None,
    figsize: t.Tuple[float, float] = (16, 12),
) -> Figure:
    """Create a comprehensive evaluation summary figure.

    Includes confusion matrix, ROC curves, PR curves, and metrics radar.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        y_scores: Predicted probabilities.
        metrics: Computed metrics dictionary.
        class_names: Optional class names.
        title: Optional super title.
        figsize: Figure size in inches.

    Returns:
        Matplotlib figure.
    """
    n_classes = y_scores.shape[1] if y_scores.ndim == 2 else 2

    if class_names is None:
        class_names = [f"Class {i}" for i in range(n_classes)]

    fig = plt.figure(figsize=figsize)

    # Create grid
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

    # 1. Confusion Matrix (top-left)
    ax1 = fig.add_subplot(gs[0, 0])
    _plot_cm_on_ax(ax1, y_true, y_pred, class_names, normalize="true")
    ax1.set_title("Confusion Matrix (Normalized)")

    # 2. ROC Curves (top-middle)
    ax2 = fig.add_subplot(gs[0, 1])
    _plot_roc_on_ax(ax2, y_true, y_scores, class_names)
    ax2.set_title("ROC Curves")

    # 3. PR Curves (top-right)
    ax3 = fig.add_subplot(gs[0, 2])
    _plot_pr_on_ax(ax3, y_true, y_scores, class_names)
    ax3.set_title("Precision-Recall Curves")

    # 4. Per-class metrics (bottom-left)
    ax4 = fig.add_subplot(gs[1, 0])
    _plot_per_class_on_ax(ax4, y_true, y_pred, class_names)
    ax4.set_title("Per-Class Metrics")

    # 5. Metrics radar (bottom-middle)
    ax5 = fig.add_subplot(gs[1, 1], projection="polar")
    _plot_radar_on_ax(ax5, metrics)
    ax5.set_title("Metrics Radar", y=1.08)

    # 6. Class distribution (bottom-right)
    ax6 = fig.add_subplot(gs[1, 2])
    _plot_distribution_on_ax(ax6, y_true, y_pred, class_names)
    ax6.set_title("Prediction Distribution")

    if title:
        fig.suptitle(title, fontsize=16, y=1.02)

    return fig


def _plot_cm_on_ax(
    ax: plt.Axes,
    y_true: npt.NDArray[np.int_],
    y_pred: npt.NDArray[np.int_],
    class_names: t.List[str],
    normalize: t.Optional[str] = "true",
) -> None:
    """Plot confusion matrix on given axes."""
    from sklearn.metrics import confusion_matrix as compute_cm

    cm = compute_cm(y_true, y_pred)
    n_classes = cm.shape[0]

    cm_display = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-10) if normalize == "true" else cm.astype(float)

    _im = ax.imshow(cm_display, interpolation="nearest", cmap="Blues")

    thresh = cm_display.max() / 2.0
    for i in range(n_classes):
        for j in range(n_classes):
            value = cm_display[i, j]
            text = f"{value:.1%}" if normalize else f"{int(value)}"
            color = "white" if value > thresh else "black"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=8)

    ax.set_xticks(np.arange(n_classes))
    ax.set_yticks(np.arange(n_classes))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")


def _plot_roc_on_ax(
    ax: plt.Axes,
    y_true: npt.NDArray[np.int_],
    y_scores: npt.NDArray[np.float32],
    class_names: t.List[str],
) -> None:
    """Plot ROC curves on given axes."""
    n_classes = y_scores.shape[1] if y_scores.ndim == 2 else 2
    y_true_bin = label_binarize(y_true, classes=np.arange(n_classes))
    colors = get_color_palette(n_classes)

    for i in range(min(n_classes, 5)):  # Limit for readability
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_scores[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colors[i], lw=1.5, label=f"{class_names[i]}: {roc_auc:.2f}")

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.7)
    ax.set_xlim((-0.02, 1.02))
    ax.set_ylim((-0.02, 1.02))
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.legend(loc="lower right", fontsize=8)


def _plot_pr_on_ax(
    ax: plt.Axes,
    y_true: npt.NDArray[np.int_],
    y_scores: npt.NDArray[np.float32],
    class_names: t.List[str],
) -> None:
    """Plot PR curves on given axes."""
    n_classes = y_scores.shape[1] if y_scores.ndim == 2 else 2
    y_true_bin = label_binarize(y_true, classes=np.arange(n_classes))
    colors = get_color_palette(n_classes)

    for i in range(min(n_classes, 5)):
        precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_scores[:, i])
        ap = auc(recall, precision)
        ax.plot(recall, precision, color=colors[i], lw=1.5, label=f"{class_names[i]}: {ap:.2f}")

    ax.set_xlim((-0.02, 1.02))
    ax.set_ylim((-0.02, 1.02))
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left", fontsize=8)


def _plot_per_class_on_ax(
    ax: plt.Axes,
    y_true: npt.NDArray[np.int_],
    y_pred: npt.NDArray[np.int_],
    class_names: t.List[str],
) -> None:
    """Plot per-class metrics on given axes."""
    from sklearn.metrics import classification_report

    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    classes = sorted([k for k in report if k.isdigit()], key=int)
    n_classes = len(classes)

    precisions = [dict(report[c])["precision"] for c in classes]
    recalls = [dict(report[c])["recall"] for c in classes]
    f1_scores = [dict(report[c])["f1-score"] for c in classes]

    x = np.arange(n_classes)
    width = 0.25

    ax.bar(x - width, precisions, width, label="Precision", color=COLORS[0], alpha=0.85)
    ax.bar(x, recalls, width, label="Recall", color=COLORS[1], alpha=0.85)
    ax.bar(x + width, f1_scores, width, label="F1", color=COLORS[2], alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(class_names[:n_classes], rotation=45, ha="right", fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_ylabel("Score")


def _plot_radar_on_ax(ax: plt.Axes, metrics: MetricDict) -> None:
    """Plot metrics radar on given polar axes."""
    metrics_to_plot = ["Acc", "BAcc", "MaP", "MaR", "MaF1", "MCC", "GMean"]
    available = [m for m in metrics_to_plot if m in metrics and not np.isnan(dict(metrics)[m])]

    values = [max(0, dict(metrics)[m]) for m in available]  # Ensure non-negative
    values = [*values, values[0]]

    angles = np.linspace(0, 2 * np.pi, len(available), endpoint=False).tolist()
    angles = [*angles, angles[0]]

    ax.plot(angles, values, "o-", linewidth=2, color=COLORS[0], markersize=6)
    ax.fill(angles, values, alpha=0.25, color=COLORS[0])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(available, fontsize=9)
    ax.set_ylim(0, 1)


def _plot_distribution_on_ax(
    ax: plt.Axes,
    y_true: npt.NDArray[np.int_],
    y_pred: npt.NDArray[np.int_],
    class_names: t.List[str],
) -> None:
    """Plot true vs predicted distribution on given axes."""
    classes = np.unique(np.concatenate([y_true, y_pred]))
    n_classes = len(classes)

    true_counts = [np.sum(y_true == c) for c in classes]
    pred_counts = [np.sum(y_pred == c) for c in classes]

    x = np.arange(n_classes)
    width = 0.35

    ax.bar(x - width / 2, true_counts, width, label="True", color=COLORS[0], alpha=0.85)
    ax.bar(x + width / 2, pred_counts, width, label="Predicted", color=COLORS[1], alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(class_names[:n_classes], rotation=45, ha="right", fontsize=9)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_ylabel("Count")
