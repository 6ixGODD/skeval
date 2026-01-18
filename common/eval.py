from __future__ import annotations

import abc
import copy
import datetime
import json
import logging
import os
import pathlib
import platform
import time
import typing as t
import uuid

import joblib
import numpy as np
import pandas as pd
import psutil
import sklearn
import typing_extensions as te

from common import visualize
from common.logger import Context
from common.logger import Logger
from common.metrics import Metric
from common.metrics import MetricDict
from common.metrics import MetricsSpec
from models.types import Estimator
from models.types import LoggingNamespaced

if t.TYPE_CHECKING:
    import numpy.typing as npt


# Type Definitions
class EvaluationResult(te.TypedDict):
    """Result dictionary from evaluation."""

    exp_id: str
    """Unique experiment identifier (8-char hex)."""

    exp_dir: str
    """Path to experiment output directory."""

    mean_metrics: MetricDict
    """Mean of all metrics across rounds and folds."""

    std_metrics: MetricDict
    """Standard deviation of metrics across rounds and folds."""

    best_metrics: MetricDict
    """Metrics from the best-performing fold."""

    total_duration: float
    """Total wall-clock time in seconds."""


class FoldResult(te.TypedDict):
    """Result from a single fold evaluation."""

    metrics: MetricDict
    """Computed metrics dictionary for this fold."""

    train_duration: float
    """Training duration in seconds."""

    infer_duration: float
    """Inference duration in seconds."""

    model: Estimator
    """The trained model instance."""

    y_true: npt.NDArray[np.int_]
    """Ground truth labels array."""

    y_pred: npt.NDArray[np.int_]
    """Predicted class labels array."""

    y_scores: npt.NDArray[np.float32]
    """Predicted probability scores array."""


class SystemInfo(te.TypedDict):
    """System information snapshot."""

    platform: str
    """Operating system platform."""

    python_version: str
    """Python version."""

    cpu_count: int
    """Number of CPU cores."""

    memory_gb: float
    """Total system memory in GB."""


class BaseEvaluator(abc.ABC):
    """Abstract base class for evaluation pipelines.

    This class provides a complete k-fold cross-validation evaluation framework.
    Subclasses define how data is loaded and how models are created/trained.

    Responsibilities (what BaseEvaluator handles):
        - Experiment lifecycle orchestration (setup → run → teardown)
        - Cross-validation loop (n_rounds * n_folds)
        - Metrics computation and aggregation
        - Logging, visualization, and result persistence
        - Model logging setup for LoggingNamespaced estimators

    NOT Responsible (what subclasses must provide):
        - Data loading logic (implement ``load_data()``)
        - Model instantiation (implement ``create_model()``)
        - Algorithm naming (implement ``algorithm_name`` property)

    Execution Pipeline::

        run()
         │
         ├─► Setup Phase
         │    ├─ Create experiment directory
         │    ├─ Save config.json
         │    ├─ Initialize Logger
         │    └─ Call _on_experiment_start()
         │
         ├─► Data Loading
         │    └─ load_data() → (X, y)  [SUBCLASS IMPLEMENTS]
         │
         ├─► Evaluation Loop
         │    │
         │    └─► for round_idx in range(n_rounds):
         │         │
         │         ├─ _on_round_start(round_idx)
         │         │
         │         └─► for fold_idx, (train, test) in kfold.split():
         │              │
         │              ├─ _on_fold_start(round_idx, fold_idx)
         │              │
         │              ├─ create_model() → model  [SUBCLASS IMPLEMENTS]
         │              │
         │              ├─ _setup_model_logging(model, ...)
         │              │
         │              ├─ train_fold(model, X_train, y_train, X_test, y_test, ...)
         │              │   │                        [SUBCLASS CAN OVERRIDE]
         │              │   ├─ model.fit(X_train, y_train)
         │              │   ├─ y_scores = model.predict_proba(X_test)
         │              │   ├─ Compute metrics
         │              │   └─ Return FoldResult
         │              │
         │              ├─ _teardown_model_logging(model, handler)
         │              │
         │              ├─ Log metrics, save model (if enabled)
         │              │
         │              ├─ Track best fold
         │              │
         │              └─ _on_fold_end(round_idx, fold_idx, fold_result)
         │
         │         └─ _on_round_end(round_idx, fold_metrics)
         │
         ├─► Result Aggregation
         │    ├─ Compute mean/std metrics
         │    ├─ Save results.csv, summary.json
         │    ├─ Save predictions (if enabled)
         │    └─ Generate visualizations (if enabled)
         │
         ├─► _on_experiment_end(result)
         │
         └─► Return EvaluationResult

    Subclass Implementation Guide:

        Required:
            - ``algorithm_name`` (property): Return algorithm identifier string
            - ``load_data()``: Return (X, y) tuple
            - ``create_model()``: Return fresh Estimator instance

        Optional:
            - ``primary_metric`` (property): Override to change from "BAcc"
            - ``config_dict`` (property): Add custom config fields for saving
            - ``train_fold()``: Override for custom training logic
            - ``_on_*`` hooks: Override for custom lifecycle handling

    Example:
        Basic custom evaluator::

            class MyEvaluator(BaseEvaluator):
                def __init__(self, data_path: str, hidden_size: int, **kwargs):
                    super().__init__(**kwargs)
                    self.data_path = data_path
                    self.hidden_size = hidden_size

                @property
                def algorithm_name(self) -> str:
                    return "MyNeuralNet"

                @property
                def primary_metric(self) -> MetricsSpec:
                    return "MaF1"  # Use Macro F1 instead of BAcc

                @property
                def config_dict(self) -> dict:
                    return {"data_path": self.data_path, "hidden_size": self.hidden_size}

                def load_data(self):
                    data = np.load(self.data_path)
                    return data["X"], data["y"]

                def create_model(self):
                    return MyNeuralNet(hidden_size=self.hidden_size)

        Evaluator with custom training loop::

            class GradientOptEvaluator(BaseEvaluator):
                ...

                def train_fold(
                    self, model, X_train, y_train, X_test, y_test, round_idx, fold_idx
                ) -> FoldResult:
                    # Custom training with early stopping, etc.
                    train_start = time.perf_counter()
                    for epoch in range(100):
                        model.partial_fit(X_train, y_train)
                        if self._should_stop(model, X_test, y_test):
                            break
                    train_duration = time.perf_counter() - train_start

                    # Inference and metrics
                    infer_start = time.perf_counter()
                    y_scores = model.predict_proba(X_test)
                    infer_duration = time.perf_counter() - infer_start

                    y_pred = np.argmax(y_scores, axis=1)
                    metrics = Metric.from_preds(...).as_dict()

                    return {
                        "metrics": metrics,
                        "train_duration": train_duration,
                        "infer_duration": infer_duration,
                        "model": model,
                        "y_true": y_test,
                        "y_pred": y_pred,
                        "y_scores": y_scores,
                    }

        Using hooks for optimization feedback::

            class EvolutionaryEvaluator(BaseEvaluator):
                def __init__(self, optimizer: EvolutionaryOptimizer, **kwargs):
                    super().__init__(**kwargs)
                    self.optimizer = optimizer
                    self.current_weights = optimizer.initial_weights()

                def _on_fold_end(self, round_idx, fold_idx, fold_result):
                    # Feed metrics back to optimizer
                    fitness = fold_result["metrics"]["BAcc"]
                    self.optimizer.update(fitness, self.current_weights)
                    self.current_weights = self.optimizer.get_best_weights()

                def create_model(self):
                    return WeightedModel(weights=self.current_weights)

    Args:
        n_rounds: Number of complete CV repetitions. Each round uses a
            different random split. Default: 5.
        n_folds: Number of folds per round. Default: 5.
        stratified: If True, use StratifiedKFold to preserve class
            distribution. Default: True.
        random_state: Random seed for reproducibility. Default: 42.
        output_dir: Root directory for experiment outputs. A subdirectory
            will be created for each run. Default: "outputs".
        experiment_name: Human-readable experiment name. Used in directory
            naming. Defaults to ``algorithm_name`` if not provided.
        save_models: If True, save trained models as joblib files.
            Default: True.
        save_predictions: If True, save predictions as JSON files.
            Default: True.
        save_visualizations: If True, generate and save plots.
            Default: True.
        verbose: If True, enable verbose console and file logging.
            Default: False.

    Attributes:
        exp_dir: Path to current experiment directory (set during run).
        exp_id: Unique 8-character hex identifier (set during run).
        start_time: Experiment start timestamp (set during run).
        logger: Logger instance (set during run).
        all_metrics: List of MetricDict from all folds.
        round_metrics: Nested list of metrics grouped by round.
        all_fold_results: List of FoldResult from all folds.
        best_metrics: MetricDict from best-performing fold.
        best_round: Round index of best fold.
        best_fold: Fold index of best fold.
    """

    def __init__(
        self,
        *,
        n_rounds: int = 5,
        n_folds: int = 5,
        stratified: bool = True,
        random_state: t.Optional[int] = 42,
        output_dir: t.Union[str, pathlib.Path] = "outputs",
        experiment_name: t.Optional[str] = None,
        save_models: bool = True,
        save_predictions: bool = True,
        save_visualizations: bool = True,
        verbose: bool = False,
    ):
        self.n_rounds = n_rounds
        self.n_folds = n_folds
        self.stratified = stratified
        self.random_state = random_state
        self.output_dir = pathlib.Path(output_dir)
        self._experiment_name = experiment_name
        self.save_models = save_models
        self.save_predictions = save_predictions
        self.save_visualizations = save_visualizations
        self.verbose = verbose

        # Runtime state
        self.exp_dir: t.Optional[pathlib.Path] = None
        self.exp_id: str = ""
        self.start_time: t.Optional[datetime.datetime] = None
        self.logger: t.Optional[Logger] = None

        # Results storage
        self.all_metrics: t.List[MetricDict] = []
        self.round_metrics: t.List[t.List[MetricDict]] = []
        self.all_fold_results: t.List[FoldResult] = []
        self.best_metrics: t.Optional[MetricDict] = None
        self.best_round: int = 0
        self.best_fold: int = 0

    @property
    @abc.abstractmethod
    def algorithm_name(self) -> str:
        """Name of the algorithm being evaluated.

        This is used for:
            - Logging and console output
            - Default experiment naming
            - Config file metadata

        Returns:
            Algorithm identifier string (e.g., "RandomForest", "XGBoost").

        Example::

            @property
            def algorithm_name(self) -> str:
                return "MyCustomClassifier"
        """

    @property
    def primary_metric(self) -> MetricsSpec:
        """Primary metric for tracking best-performing fold.

        The fold with the highest value of this metric is recorded as
        ``best_metrics``. Override to use a different metric.

        Returns:
            Metric key string. Default: "BAcc" (Balanced Accuracy).

        Example::

            @property
            def primary_metric(self) -> MetricsSpec:
                return "MaF1"  # Track by Macro F1 instead
        """
        return "BAcc"

    @property
    def experiment_name(self) -> str:
        """Experiment name for output directory and logging.

        Returns:
            Experiment name string. Defaults to ``algorithm_name``.
        """
        return self._experiment_name or self.algorithm_name

    @property
    def config_dict(self) -> t.Dict[str, t.Any]:
        """Additional configuration to save in config.json.

        Override to include subclass-specific parameters.

        Returns:
            Dictionary of configuration key-value pairs.

        Example::

            @property
            def config_dict(self) -> dict:
                return {
                    "dataset": str(self.dataset),
                    "learning_rate": self.lr,
                    "hidden_layers": self.hidden_layers,
                }
        """
        return {}

    # Abstract Methods (subclass MUST implement)
    @abc.abstractmethod
    def load_data(self) -> t.Tuple[npt.NDArray[np.float64], npt.NDArray[np.int_]]:
        """Load and preprocess the dataset.

        This method is called once at the beginning of ``run()``.
        Implement to load data from any source (files, databases, etc.).

        Preprocessing such as scaling, encoding, or feature selection
        should be done here.

        Returns:
            Tuple of:
                - X: Feature matrix, shape (n_samples, n_features), dtype float64
                - y: Label vector, shape (n_samples,), dtype int

        Example::

            def load_data(self):
                df = pd.read_csv(self.csv_path)
                X = df.drop("target", axis=1).values.astype(np.float64)
                y = df["target"].values.astype(np.int_)
                X = StandardScaler().fit_transform(X)
                return X, y
        """

    @abc.abstractmethod
    def create_model(self) -> Estimator:
        """Create a fresh model instance for training.

        Called at the beginning of each fold. Must return a new instance
        (not a reference to the same object) to ensure independence
        between folds.

        The returned object must implement the ``Estimator`` protocol:
            - ``fit(X, y) -> self``
            - ``predict(X) -> y_pred``
            - ``predict_proba(X) -> y_scores``

        Returns:
            New Estimator instance ready for training.

        Example::

            def create_model(self):
                return RandomForestClassifier(
                    n_estimators=100,
                    random_state=self.random_state,
                )

        Note:
            For sklearn estimators, you may use ``clone()`` if storing
            a template::

                def create_model(self):
                    from sklearn.base import clone

                    return clone(self.estimator_template)
        """

    # Template Methods (subclass CAN override)
    def train_fold(
        self,
        model: Estimator,
        X_train: npt.NDArray[np.float64],
        y_train: npt.NDArray[np.int_],
        X_test: npt.NDArray[np.float64],
        y_test: npt.NDArray[np.int_],
        round_idx: int,
        fold_idx: int,
    ) -> FoldResult:
        """Train and evaluate model on a single fold.

        Default implementation performs standard sklearn-style training:
            1. ``model.fit(X_train, y_train)``
            2. ``y_scores = model.predict_proba(X_test)``
            3. Compute metrics via ``Metric.from_preds()``

        Override for custom training logic such as:
            - Early stopping
            - Custom loss functions
            - Iterative/online learning
            - Multi-stage training

        Args:
            model: Fresh model instance from ``create_model()``.
            X_train: Training features, shape (n_train, n_features).
            y_train: Training labels, shape (n_train,).
            X_test: Test features, shape (n_test, n_features).
            y_test: Test labels, shape (n_test,).
            round_idx: Current round index (0-based).
            fold_idx: Current fold index (0-based).

        Returns:
            FoldResult containing:
                - metrics: Computed MetricDict
                - train_duration: Training time in seconds
                - infer_duration: Inference time in seconds
                - model: The trained model
                - y_true: Test labels
                - y_pred: Predicted labels
                - y_scores: Predicted probabilities
        """
        train_start = time.perf_counter()
        model.fit(X_train, y_train)
        train_duration = time.perf_counter() - train_start

        infer_start = time.perf_counter()
        y_scores = model.predict_proba(X_test)
        infer_duration = time.perf_counter() - infer_start

        y_scores = np.nan_to_num(y_scores, nan=0.0).astype(np.float32)
        y_pred = np.argmax(y_scores, axis=1).astype(np.int_)

        metrics = Metric.from_preds(y_true=y_test, y_scores=y_scores, y_pred=y_pred).as_dict()

        return {
            "metrics": metrics,
            "train_duration": train_duration,
            "infer_duration": infer_duration,
            "model": model,
            "y_true": y_test,
            "y_pred": y_pred,
            "y_scores": y_scores,
        }

    def _on_experiment_start(self) -> None:  # noqa: B027
        """Hook called after setup, before data loading.

        Override for custom initialization logic.

        Called after:
            - Experiment directory created
            - Config saved
            - Logger initialized

        Called before:
            - ``load_data()``
        """

    def _on_experiment_end(self, result: EvaluationResult) -> None:  # noqa: B027
        """Hook called after all processing, before returning.

        Override for custom cleanup or final processing.

        Args:
            result: The EvaluationResult that will be returned.

        Called after:
            - All rounds/folds completed
            - Results saved
            - Visualizations generated
        """

    def _on_round_start(self, round_idx: int) -> None:  # noqa: B027
        """Hook called at the start of each round.

        Args:
            round_idx: Current round index (0-based).
        """

    def _on_round_end(self, round_idx: int, fold_metrics: t.List[MetricDict]) -> None:  # noqa: B027
        """Hook called at the end of each round.

        Args:
            round_idx: Current round index (0-based).
            fold_metrics: List of MetricDict from all folds in this round.
        """

    def _on_fold_start(self, round_idx: int, fold_idx: int) -> None:  # noqa: B027
        """Hook called at the start of each fold.

        Args:
            round_idx: Current round index (0-based).
            fold_idx: Current fold index (0-based).
        """

    def _on_fold_end(self, round_idx: int, fold_idx: int, fold_result: FoldResult) -> None:  # noqa: B027
        """Hook called at the end of each fold.

        Useful for:
            - Logging custom metrics
            - Updating optimization parameters
            - Triggering callbacks

        Args:
            round_idx: Current round index (0-based).
            fold_idx: Current fold index (0-based).
            fold_result: Complete results from this fold.

        Example::

            def _on_fold_end(self, round_idx, fold_idx, fold_result):
                # Update evolutionary optimizer with fold performance
                fitness = fold_result["metrics"]["BAcc"]
                self.optimizer.report_fitness(fitness)
                self.weights = self.optimizer.get_best_weights()
        """

    # Public API
    def run(self) -> EvaluationResult:
        """Execute the complete evaluation experiment.

        This is the main entry point. It orchestrates the entire
        evaluation pipeline:

            1. Setup experiment directory and logging
            2. Load data via ``load_data()``
            3. Run n_rounds * n_folds cross-validation
            4. Aggregate and save results
            5. Generate visualizations

        Returns:
            EvaluationResult with aggregated metrics and metadata.

        Raises:
            Any exceptions from ``load_data()``, ``create_model()``,
            or ``train_fold()`` will propagate up.

        Example::

            evaluator = MyEvaluator(data_path="data.npz", n_rounds=3)
            result = evaluator.run()
            print(f"Mean BAcc: {result['mean_metrics']['BAcc']:.4f}")
        """
        from .cli import console

        console.banner("Classification Evaluation", subtitle=self.experiment_name)

        # Obtain system info
        system_info: SystemInfo = {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "cpu_count": psutil.cpu_count(logical=True) or 1,
            "memory_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        }
        console.info("System Info:")
        console.table_dict(system_info)
        console.separator()
        sysinfo_file = self.output_dir / "system_info.json"
        with sysinfo_file.open("w") as f:
            json.dump(system_info, f, indent=2)

        # Setup experiment
        self.exp_id = uuid.uuid4().hex[:8]
        self.start_time = datetime.datetime.now()
        timestamp = self.start_time.strftime("%Y%m%d_%H%M%S")
        self.exp_dir = self.output_dir / f"{self.experiment_name}_{timestamp}_{self.exp_id}"
        self.exp_dir.mkdir(parents=True, exist_ok=True)

        # Save config
        config = {
            "algorithm_name": self.algorithm_name,
            "primary_metric": self.primary_metric,
            "n_rounds": self.n_rounds,
            "n_folds": self.n_folds,
            "stratified": self.stratified,
            "random_state": self.random_state,
            "experiment_name": self.experiment_name,
            **self.config_dict,
        }
        with (self.exp_dir / "config.json").open("w") as f:
            json.dump(config, f, indent=2, default=str)

        # Setup logger
        context: Context = {
            "id": self.exp_id,
            "experiment_name": self.experiment_name,
            "algorithm": self.algorithm_name,
            "start_time": self.start_time.isoformat(),
        }
        self.logger = Logger(self.exp_dir / "log.jsonl", context)

        console.info(f"Experiment ID: {self.exp_id}")
        console.info(f"Algorithm: {self.algorithm_name}")
        console.info(f"Output: {self.exp_dir}")
        console.separator()

        self._on_experiment_start()

        # Load data
        console.header("Loading Data")
        X, y = self.load_data()
        n_classes = len(np.unique(y))
        console.info(f"  Samples: {X.shape[0]}, Features: {X.shape[1]}, Classes: {n_classes}")

        # Run evaluation
        console.header("Evaluation")
        total_start = time.perf_counter()

        from sklearn.model_selection import KFold
        from sklearn.model_selection import StratifiedKFold

        kf_cls = StratifiedKFold if self.stratified else KFold
        kf = kf_cls(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)

        for round_idx in range(self.n_rounds):
            console.step(f"Round {round_idx + 1}/{self.n_rounds}")
            self._on_round_start(round_idx)

            fold_metrics: t.List[MetricDict] = []

            for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X, y)):
                self._on_fold_start(round_idx, fold_idx)

                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]

                # Create model and setup logging
                model = self.create_model()
                log_handler = self._setup_model_logging(model, round_idx, fold_idx)

                try:
                    fold_result = self.train_fold(model, X_train, y_train, X_test, y_test, round_idx, fold_idx)
                finally:
                    self._teardown_model_logging(model, log_handler)

                metrics = fold_result["metrics"]
                fold_metrics.append(metrics)
                self.all_fold_results.append(fold_result)

                # Log
                if self.logger:
                    self.logger.log_step(
                        round=round_idx,
                        fold=fold_idx,
                        train_duration=fold_result["train_duration"],
                        infer_duration=fold_result["infer_duration"],
                        n_train_samples=len(X_train),
                        n_test_samples=len(X_test),
                        metrics=metrics,
                    )

                # Save model
                if self.save_models:
                    models_dir = self.exp_dir / "models"
                    models_dir.mkdir(exist_ok=True)
                    model_path = models_dir / f"model_r{round_idx}_f{fold_idx}.joblib"
                    joblib.dump(fold_result["model"], model_path)

                # Console output
                console.info(
                    f"  Fold {fold_idx + 1}: "
                    f"{self.primary_metric}={metrics[self.primary_metric]:.4f}, "
                    f"MaF1={metrics['MaF1']:.4f}, "
                    f"train={fold_result['train_duration']:.1f}s"
                )

                # Track best
                if self.best_metrics is None or metrics[self.primary_metric] > self.best_metrics[self.primary_metric]:
                    self.best_metrics = metrics
                    self.best_round = round_idx
                    self.best_fold = fold_idx

                self._on_fold_end(round_idx, fold_idx, fold_result)

            # Round summary
            mean_m = {k: float(np.nanmean([m[k] for m in fold_metrics])) for k in fold_metrics[0]}  # type: ignore
            std_m = {k: float(np.nanstd([m[k] for m in fold_metrics])) for k in fold_metrics[0]}  # type: ignore

            if self.logger:
                self.logger.log_round(
                    round=round_idx,
                    n_folds=self.n_folds,
                    mean_metrics=mean_m,  # type: ignore
                    std_metrics=std_m,  # type: ignore
                    total_train_duration=sum(r["train_duration"] for r in self.all_fold_results[-self.n_folds :]),
                    total_infer_duration=sum(r["infer_duration"] for r in self.all_fold_results[-self.n_folds :]),
                )

            self.round_metrics.append(fold_metrics)
            self.all_metrics.extend(fold_metrics)

            console.success(
                f"Round {round_idx + 1}: "
                f"{self.primary_metric}={mean_m[self.primary_metric]:.4f}±{std_m[self.primary_metric]:.4f}"
            )

            self._on_round_end(round_idx, fold_metrics)

        total_duration = time.perf_counter() - total_start

        # Compute final metrics
        mean_metrics = {k: float(np.nanmean([m[k] for m in self.all_metrics])) for k in self.all_metrics[0]}  # type: ignore
        std_metrics = {k: float(np.nanstd([m[k] for m in self.all_metrics])) for k in self.all_metrics[0]}  # type: ignore

        # Log experiment summary
        if self.logger and self.best_metrics:
            self.logger.log_exp(
                n_rounds=self.n_rounds,
                n_folds=self.n_folds,
                total_steps=len(self.all_metrics),
                mean_metrics=mean_metrics,  # type: ignore
                std_metrics=std_metrics,  # type: ignore
                total_duration=total_duration,
                best_round=self.best_round,
                best_fold=self.best_fold,
                best_metrics=self.best_metrics,
            )
            self.logger.close()

        # Save results
        console.header("Saving Results")

        # CSV
        rows = []
        for i, m in enumerate(self.all_metrics):
            rows.append({"round": i // self.n_folds, "fold": i % self.n_folds, **m})
        df = pd.DataFrame(rows)
        df.to_csv(self.exp_dir / "results.csv", index=False)

        # Summary JSON
        with (self.exp_dir / "summary.json").open("w") as f:
            json.dump({"mean": mean_metrics, "std": std_metrics}, f, indent=2)

        # Predictions
        if self.save_predictions:
            preds_dir = self.exp_dir / "predictions"
            preds_dir.mkdir(exist_ok=True)
            for i, fr in enumerate(self.all_fold_results):
                with (preds_dir / f"pred_r{i // self.n_folds}_f{i % self.n_folds}.json").open("w") as f:
                    json.dump(
                        {
                            "y_true": fr["y_true"].tolist(),
                            "y_pred": fr["y_pred"].tolist(),
                            "y_scores": fr["y_scores"].tolist(),
                        },
                        f,
                    )

        console.info(f"  Results saved to {self.exp_dir}")

        # Visualizations
        if self.save_visualizations and self.all_fold_results:
            console.header("Generating Visualizations")
            viz_dir = self.exp_dir / "visualizations"
            viz_dir.mkdir(exist_ok=True)

            # Metrics across folds
            fig = visualize.plot_fold_metrics(self.all_metrics, metric_name=self.primary_metric)
            visualize.save_figure(fig, viz_dir / f"fold_{self.primary_metric.lower()}.png")

            fig = visualize.plot_metrics_comparison(self.all_metrics)
            visualize.save_figure(fig, viz_dir / "metrics_comparison.png")

            fig = visualize.plot_metrics_heatmap(self.all_metrics)
            visualize.save_figure(fig, viz_dir / "metrics_heatmap.png")

            # Round summary
            if self.round_metrics:
                round_means = [{k: float(np.nanmean([m[k] for m in rm])) for k in rm[0]} for rm in self.round_metrics]  # type: ignore
                fig = visualize.plot_round_summary(round_means)  # type: ignore
                visualize.save_figure(fig, viz_dir / "round_summary.png")

            # Use last fold for detailed plots
            last = self.all_fold_results[-1]
            y_true, y_pred, y_scores = last["y_true"], last["y_pred"], last["y_scores"]

            fig = visualize.plot_confusion_matrix(y_true, y_pred, normalize="true")
            visualize.save_figure(fig, viz_dir / "confusion_matrix.png")

            fig = visualize.plot_roc_curve_multiclass(y_true, y_scores)
            visualize.save_figure(fig, viz_dir / "roc_curves.png")

            fig = visualize.plot_pr_curve_multiclass(y_true, y_scores)
            visualize.save_figure(fig, viz_dir / "pr_curves.png")

            fig = visualize.plot_per_class_metrics(y_true, y_pred)
            visualize.save_figure(fig, viz_dir / "per_class_metrics.png")

            fig = visualize.plot_evaluation_summary(y_true, y_pred, y_scores, last["metrics"])
            visualize.save_figure(fig, viz_dir / "summary.png")

            console.success("Visualizations saved")

        # Build result
        result: EvaluationResult = {
            "exp_id": self.exp_id,
            "exp_dir": str(self.exp_dir),
            "mean_metrics": mean_metrics,  # type: ignore
            "std_metrics": std_metrics,  # type: ignore
            "best_metrics": self.best_metrics or mean_metrics,  # type: ignore
            "total_duration": total_duration,
        }

        self._on_experiment_end(result)

        # Final output
        console.header("Evaluation Complete")
        console.info(f"Duration: {total_duration:.1f}s")
        if self.best_metrics:
            console.info(
                f"Best {self.primary_metric}: {self.best_metrics[self.primary_metric]:.4f} "
                f"(R{self.best_round + 1}/F{self.best_fold + 1})"
            )
        console.separator()
        console.info("Mean Metrics:")
        console.key_value({k: f"{v:.4f}±{std_metrics[k]:.4f}" for k, v in mean_metrics.items()}, indent=1)
        console.separator()
        console.success(f"Results: {self.exp_dir}")

        return result

    def reset(self) -> None:
        """Reset evaluator state for re-running.

        Clears all runtime state while preserving configuration.
        Call this before ``run()`` if you want to re-run the same
        evaluator instance.

        Clears:
            - exp_dir, exp_id, start_time, logger
            - all_metrics, round_metrics, all_fold_results
            - best_metrics, best_round, best_fold
        """
        self.exp_dir = None
        self.exp_id = ""
        self.start_time = None
        self.logger = None
        self.all_metrics = []
        self.round_metrics = []
        self.all_fold_results = []
        self.best_metrics = None
        self.best_round = 0
        self.best_fold = 0

    # Internal Helpers
    def _setup_model_logging(self, model: Estimator, round_idx: int, fold_idx: int) -> t.Optional[logging.Handler]:
        """Set up file logging for LoggingNamespaced models.

        If the model implements ``LoggingNamespaced`` protocol, creates
        a file handler for the model's logging namespace.

        Args:
            model: The model instance (may or may not be LoggingNamespaced).
            round_idx: Current round index.
            fold_idx: Current fold index.

        Returns:
            The logging Handler if created, None otherwise.

        Note:
            This is called automatically by ``run()``. Subclasses
            generally don't need to call or override this.
        """
        if not isinstance(model, LoggingNamespaced) or self.exp_dir is None:
            return None

        namespace = model.__logging_namespace__
        logger = logging.getLogger(namespace)
        logger.setLevel(logging.DEBUG)

        logs_dir = self.exp_dir / "logs"
        logs_dir.mkdir(exist_ok=True)

        handler = logging.FileHandler(logs_dir / f"{namespace.replace('.', '_')}_r{round_idx}_f{fold_idx}.log")
        handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s => %(message)s"))
        logger.addHandler(handler)

        if self.verbose:
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s => %(message)s"))
            logger.addHandler(console_handler)

        return handler

    def _teardown_model_logging(self, model: Estimator, handler: t.Optional[logging.Handler]) -> None:
        """Remove logging handler after fold completion.

        Args:
            model: The model instance.
            handler: Handler returned by ``_setup_model_logging()``.

        Note:
            This is called automatically by ``run()``. Subclasses
            generally don't need to call or override this.
        """
        if handler is None or not isinstance(model, LoggingNamespaced):
            return
        logger = logging.getLogger(model.__logging_namespace__)
        logger.removeHandler(handler)
        handler.close()

    # Class Methods
    @classmethod
    def load(
        cls,
        path: t.Union[str, pathlib.Path, "os.PathLike[str]"],
        varname: str = "__evaluator__",
    ) -> "BaseEvaluator":
        """Load an evaluator instance from a Python module file.

        The module should define an evaluator instance in a variable
        (default name: ``__evaluator__``).

        Args:
            path: Path to the Python module file.
            varname: Name of the variable containing the evaluator.
                Default: "__evaluator__".

        Returns:
            The loaded BaseEvaluator instance.

        Raises:
            FileNotFoundError: If module file doesn't exist.
            ImportError: If module can't be loaded.
            ValueError: If variable is not defined in module.
            TypeError: If variable is not a BaseEvaluator instance.

        Example:
            Module file (experiments/my_exp.py)::

                from common.eval import StandardEvaluator
                from sklearn.ensemble import RandomForestClassifier

                __evaluator__ = StandardEvaluator(
                    dataset="data/dataset.joblib",
                    estimator=RandomForestClassifier(n_estimators=100),
                    n_rounds=5,
                )

            Loading and running::

                from common.eval import BaseEvaluator

                evaluator = BaseEvaluator.load("experiments/my_exp.py")
                result = evaluator.run()
        """
        import importlib.util

        path = pathlib.Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Module not found: {path}")

        spec = importlib.util.spec_from_file_location("eval_module", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load: {path}")

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        if not hasattr(module, varname):
            raise ValueError(f"Module must define '{varname}'")

        evaluator = getattr(module, varname)
        if not isinstance(evaluator, BaseEvaluator):
            raise TypeError(f"'{varname}' must be BaseEvaluator, got {type(evaluator)}")

        return evaluator


# Standard Evaluator
class StandardEvaluator(BaseEvaluator):
    """Standard evaluator for sklearn-compatible estimators.

    A ready-to-use evaluator that works with any sklearn-compatible
    estimator. Handles dataset loading and model cloning automatically.

    This is the simplest way to evaluate a classifier - just provide
    the dataset path and estimator instance.

    Args:
        dataset: Path to dataset file (loaded via ``Dataset.load()``).
        estimator: sklearn-compatible estimator instance. Must implement
            ``fit()``, ``predict()``, and ``predict_proba()``.
        algorithm_name: Override algorithm name. Defaults to estimator
            class name (e.g., "RandomForestClassifier").
        primary_metric: Metric for tracking best fold. Default: "BAcc".
        n_rounds: Number of CV rounds. Default: 5.
        n_folds: Number of folds per round. Default: 5.
        stratified: Use stratified k-fold. Default: True.
        random_state: Random seed. Default: 42.
        output_dir: Output directory root. Default: "outputs".
        experiment_name: Experiment name. Defaults to estimator class name.
        save_models: Save trained models. Default: True.
        save_predictions: Save predictions. Default: True.
        save_visualizations: Generate plots. Default: True.
        verbose: Verbose logging. Default: False.

    Example::

        from sklearn.ensemble import RandomForestClassifier
        from sklearn.svm import SVC
        from common.eval import StandardEvaluator, run

        # Single evaluator
        evaluator = StandardEvaluator(
            dataset="data/my_dataset.joblib",
            estimator=RandomForestClassifier(n_estimators=100),
            n_rounds=3,
            n_folds=5,
        )
        result = evaluator.run()
        print(f"BAcc: {result['mean_metrics']['BAcc']:.4f}")

        # Multiple evaluators
        evaluators = [
            StandardEvaluator(
                dataset="data/dataset.joblib",
                estimator=RandomForestClassifier(),
                experiment_name="RF",
            ),
            StandardEvaluator(
                dataset="data/dataset.joblib",
                estimator=SVC(probability=True),
                experiment_name="SVM",
            ),
        ]
        results = run(evaluators)
    """

    def __init__(
        self,
        *,
        dataset: t.Union[str, pathlib.Path],
        estimator: Estimator,
        algorithm_name: t.Optional[str] = None,
        primary_metric: MetricsSpec = "BAcc",
        n_rounds: int = 5,
        n_folds: int = 5,
        stratified: bool = True,
        random_state: t.Optional[int] = 42,
        output_dir: t.Union[str, pathlib.Path] = "outputs",
        experiment_name: t.Optional[str] = None,
        save_models: bool = True,
        save_predictions: bool = True,
        save_visualizations: bool = True,
        verbose: bool = False,
    ) -> None:
        super().__init__(
            n_rounds=n_rounds,
            n_folds=n_folds,
            stratified=stratified,
            random_state=random_state,
            output_dir=output_dir,
            experiment_name=experiment_name or type(estimator).__name__,
            save_models=save_models,
            save_predictions=save_predictions,
            save_visualizations=save_visualizations,
            verbose=verbose,
        )
        self.dataset = pathlib.Path(dataset)
        self.estimator = estimator
        self._algo_name = algorithm_name or type(estimator).__name__
        self._primary_metric = primary_metric

    @property
    def algorithm_name(self) -> str:
        return self._algo_name

    @property
    def primary_metric(self) -> MetricsSpec:
        return self._primary_metric

    def load_data(self) -> t.Tuple[npt.NDArray[np.float64], npt.NDArray[np.int_]]:
        from sklearn.preprocessing import StandardScaler

        from .dataset import Dataset

        ds = Dataset.load(self.dataset)
        X = StandardScaler().fit_transform(ds.data.astype(np.float64))
        y = ds.target.astype(np.int_)
        return X, y

    def create_model(self) -> Estimator:
        if isinstance(self.estimator, sklearn.base.BaseEstimator):
            return sklearn.clone(self.estimator)  # type: ignore
        return copy.deepcopy(self.estimator)

    @property
    def config_dict(self) -> t.Dict[str, t.Any]:
        return {
            "dataset": str(self.dataset),
            "estimator_class": type(self.estimator).__name__,
            "estimator_params": (self.estimator.get_params() if hasattr(self.estimator, "get_params") else {}),
        }


def run(
    evaluator: t.Union[BaseEvaluator, t.List[BaseEvaluator]],
    *,
    parallel: bool = False,
) -> t.Union[EvaluationResult, t.List[EvaluationResult]]:
    """Run one or more evaluators.

    Convenience function for running evaluations. Handles both single
    evaluators and lists.

    Args:
        evaluator: Single evaluator or list of evaluators.
        parallel: If True and multiple evaluators, run in parallel
            using ProcessPoolExecutor. Default: False.

    Returns:
        Single EvaluationResult if input was single evaluator,
        list of EvaluationResult if input was list.

    Example::

        from common.eval import StandardEvaluator, run

        # Single
        ev = StandardEvaluator(dataset="data.joblib", estimator=RFC())
        result = run(ev)

        # Multiple sequential
        evs = [StandardEvaluator(...), StandardEvaluator(...)]
        results = run(evs)

        # Multiple parallel
        results = run(evs, parallel=True)

    Warning:
        Parallel execution uses multiprocessing. Ensure your estimators
        and data are picklable. Some estimators (e.g., those with
        lambda functions) may not work in parallel mode.
    """
    if isinstance(evaluator, list):
        if parallel:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor() as ex:
                return list(ex.map(lambda e: e.run(), evaluator))
        return [e.run() for e in evaluator]
    return evaluator.run()
