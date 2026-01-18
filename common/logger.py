from __future__ import annotations

import datetime
import os
import typing as t

import loguru
import typing_extensions as te

if t.TYPE_CHECKING:
    from .metrics import MetricDict


class Context(te.TypedDict):
    """Context information for log entries."""

    id: str
    """Unique identifier for the experiment session."""

    experiment_name: str
    """Name of the experiment."""

    algorithm: str
    """Name of the algorithm being executed."""

    start_time: str
    """ISO format timestamp when the experiment started."""


class LogBase(te.TypedDict):
    """Base structure for all log entries."""

    type: str
    """Type of the log entry."""

    context: Context
    """Contextual information about the experiment."""

    timestamp: str
    """ISO format timestamp of the log entry."""


class StepLog(LogBase):
    """Log entry for a single training/evaluation step."""

    type: t.Literal["step"]
    """Log entry type.

    Fixed to 'step'.
    """

    round: int
    """Current training round (0-indexed)."""

    fold: int
    """Current fold index (0-indexed)."""

    train_duration: float
    """Duration of the training phase in seconds."""

    infer_duration: float
    """Duration of the inference phase in seconds."""

    infer_fps: float
    """Inference speed in frames per second."""

    n_train_samples: int
    """Number of training samples."""

    n_test_samples: int
    """Number of test samples."""

    metrics: "MetricDict"
    """Evaluation metrics for this step."""


class RoundSummaryLog(LogBase):
    """Log entry for round summary."""

    type: t.Literal["round_summary"]
    """Log entry type.

    Fixed to 'round_summary'.
    """

    round: int
    """Completed round index."""

    n_folds: int
    """Number of folds in this round."""

    mean_metrics: "MetricDict"
    """Mean metrics across all folds."""

    std_metrics: "MetricDict"
    """Standard deviation of metrics across folds."""

    total_train_duration: float
    """Total training time for this round."""

    total_infer_duration: float
    """Total inference time for this round."""


class ExperimentSummaryLog(LogBase):
    """Log entry for final experiment summary."""

    type: t.Literal["experiment_summary"]
    """Log entry type.

    Fixed to 'experiment_summary'.
    """

    n_rounds: int
    """Total number of rounds."""

    n_folds: int
    """Number of folds per round."""

    total_steps: int
    """Total number of training steps."""

    mean_metrics: "MetricDict"
    """Mean metrics across all rounds and folds."""

    std_metrics: "MetricDict"
    """Standard deviation of metrics."""

    total_duration: float
    """Total experiment duration in seconds."""

    best_round: int
    """Round with best performance."""

    best_fold: int
    """Fold with best performance."""

    best_metrics: "MetricDict"
    """Best metrics achieved."""


class OptimizationStepLog(LogBase):
    """Log entry for weight optimization step."""

    type: t.Literal["optimization_step"]
    """Log entry type.

    Fixed to 'optimization_step'.
    """

    iteration: int
    """Current optimization iteration."""

    best_score: float
    """Best fitness score so far."""

    current_weights: t.List[float]
    """Current best weight vector."""

    population_scores: t.List[float]
    """Scores of current population."""


class ModelSavedLog(LogBase):
    """Log entry for model saving."""

    type: t.Literal["model_saved"]
    """Log entry type.

    Fixed to 'model_saved'.
    """

    round: int
    """Round index."""

    fold: int
    """Fold index."""

    model_path: str
    """Path where model was saved."""

    model_size_bytes: int
    """Size of saved model in bytes."""


class ErrorLog(LogBase):
    """Log entry for errors."""

    type: t.Literal["error"]
    """Log entry type.

    Fixed to 'error'.
    """

    error_type: str
    """Type of the exception."""

    error_message: str
    """Error message."""

    round: t.Optional[int]
    """Round where error occurred, if applicable."""

    fold: t.Optional[int]
    """Fold where error occurred, if applicable."""

    traceback: t.Optional[str]
    """Full traceback string."""


# Type alias for all log types
LogEntry = t.Union[
    StepLog,
    RoundSummaryLog,
    ExperimentSummaryLog,
    OptimizationStepLog,
    ModelSavedLog,
    ErrorLog,
]


class Logger:
    """Logger for experiment tracking.

    Manages structured logging to JSONL files with support for
    various log entry types.

    Args:
        log_path: Path to the JSONL log file.
        context: Context information for all log entries.

    Example:
        ```python
        from common.logger import ExperimentLogger, Context

        context: Context = {
            "id": "exp_001",
            "experiment_name": "my_experiment",
            "algorithm": "RandomForest",
            "start_time": datetime.now().isoformat(),
        }

        logger = ExperimentLogger("logs/experiment.jsonl", context)
        logger.log_step(round=0, fold=0, train_duration=10.5, ...)
        logger.close()
        ```
    """

    def __init__(self, log_path: t.Union[str, os.PathLike[str]], context: Context):
        self.log_path = log_path
        self.context = context
        self.loguru = loguru.logger.bind()

        # Remove default handler and add file handler
        self.loguru.remove()
        self.hid = self.loguru.add(log_path, format="{message}", serialize=True, level="INFO")

    def _create_base(self, log_type: str) -> t.Dict[str, t.Any]:
        """Create base log entry structure."""
        return {
            "type": log_type,
            "context": self.context,
            "timestamp": datetime.datetime.now().isoformat(),
        }

    def log_step(
        self,
        *,
        round: int,
        fold: int,
        train_duration: float,
        infer_duration: float,
        n_train_samples: int,
        n_test_samples: int,
        metrics: "MetricDict",
    ) -> None:
        """Log a training/evaluation step."""
        entry = self._create_base("step")
        entry.update({
            "round": round,
            "fold": fold,
            "train_duration": train_duration,
            "infer_duration": infer_duration,
            "infer_fps": n_test_samples / infer_duration if infer_duration > 0 else 0,
            "n_train_samples": n_train_samples,
            "n_test_samples": n_test_samples,
            "metrics": metrics,
        })
        self.loguru.bind(**entry).info("step")

    def log_round(
        self,
        *,
        round: int,
        n_folds: int,
        mean_metrics: "MetricDict",
        std_metrics: "MetricDict",
        total_train_duration: float,
        total_infer_duration: float,
    ) -> None:
        """Log round summary."""
        entry = self._create_base("round_summary")
        entry.update({
            "round": round,
            "n_folds": n_folds,
            "mean_metrics": mean_metrics,
            "std_metrics": std_metrics,
            "total_train_duration": total_train_duration,
            "total_infer_duration": total_infer_duration,
        })
        self.loguru.bind(**entry).info("round_summary")

    def log_exp(
        self,
        *,
        n_rounds: int,
        n_folds: int,
        total_steps: int,
        mean_metrics: "MetricDict",
        std_metrics: "MetricDict",
        total_duration: float,
        best_round: int,
        best_fold: int,
        best_metrics: "MetricDict",
    ) -> None:
        """Log final experiment summary."""
        entry = self._create_base("experiment_summary")
        entry.update({
            "n_rounds": n_rounds,
            "n_folds": n_folds,
            "total_steps": total_steps,
            "mean_metrics": mean_metrics,
            "std_metrics": std_metrics,
            "total_duration": total_duration,
            "best_round": best_round,
            "best_fold": best_fold,
            "best_metrics": best_metrics,
        })
        self.loguru.bind(**entry).info("experiment_summary")

    def log_optstep(
        self,
        *,
        iteration: int,
        best_score: float,
        current_weights: t.List[float],
        population_scores: t.List[float],
    ) -> None:
        """Log weight optimization step."""
        entry = self._create_base("optimization_step")
        entry.update({
            "iteration": iteration,
            "best_score": best_score,
            "current_weights": current_weights,
            "population_scores": population_scores,
        })
        self.loguru.bind(**entry).info("optimization_step")

    def log_model_saved(
        self,
        *,
        round: int,
        fold: int,
        model_path: str,
        model_size_bytes: int,
    ) -> None:
        """Log model saving event."""
        entry = self._create_base("model_saved")
        entry.update({
            "round": round,
            "fold": fold,
            "model_path": model_path,
            "model_size_bytes": model_size_bytes,
        })
        self.loguru.bind(**entry).info("model_saved")

    def log_error(
        self,
        *,
        error: Exception,
        round: t.Optional[int] = None,
        fold: t.Optional[int] = None,
        include_traceback: bool = True,
    ) -> None:
        """Log an error."""
        import traceback as tb

        entry = self._create_base("error")
        entry.update({
            "error_type": type(error).__name__,
            "error_message": str(error),
            "round": round,
            "fold": fold,
            "traceback": tb.format_exc() if include_traceback else None,
        })
        self.loguru.bind(**entry).error("error")

    def close(self) -> None:
        """Close the logger and flush all pending writes."""
        self.loguru.remove(self.hid)
