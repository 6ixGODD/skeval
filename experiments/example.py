"""Random Forest baseline experiment (skeval).

This file defines a single evaluator instance named ``__evaluator__``.
The CLI entrypoint ``scripts/eval.py`` (or ``BaseEvaluator.load``) will
import this module and execute ``__evaluator__.run()``.

Design goals of this example:
    - Provide a clean, reproducible baseline using a classical ML model.
    - Use StandardEvaluator so the experiment stays "configuration-only"
      (no custom pipeline code in the experiment file).
    - Demonstrate where to control:
        - CV protocol (rounds/folds/stratification)
        - Output directory layout
        - Primary metric for model selection across folds

Notes:
    - The dataset path refers to a joblib-serialized Dataset object
      compatible with ``common.dataset.Dataset``.
    - ``StandardEvaluator`` will standardize features via StandardScaler
      by default (see its ``load_data`` implementation).
"""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier

from common.eval import StandardEvaluator

# ------------------------------------------------------------------------------
# Evaluator object required by the experiment loader
# ------------------------------------------------------------------------------
# The evaluation runner expects the experiment module to define a variable
# (default name: "__evaluator__") that is an instance of BaseEvaluator.
# You can change the variable name via CLI:  --varname NAME
__evaluator__ = StandardEvaluator(
    # Path to the dataset file.
    # Expected format: joblib file containing keys like ids/data/target/(info).
    dataset="data/dataset.joblib",
    # The estimator under evaluation.
    # Requirements:
    # - Must implement fit(X, y), predict(X), and predict_proba(X).
    # - For sklearn models, StandardEvaluator will clone() it per fold, which
    #   ensures fold independence and avoids leakage across folds.
    estimator=RandomForestClassifier(
        # Number of trees. More trees usually reduce variance but cost time.
        n_estimators=100,
        # Limit tree depth to reduce overfitting (dataset-dependent).
        max_depth=10,
        # Seed inside the estimator (separate from CV split seed).
        random_state=42,
        # Optional: class_weight can be helpful for imbalance.
        # Try "balanced" if minority class recall is poor.
        # class_weight="balanced",
    ),
    # Metric used to pick the best fold across all folds/rounds.
    # Must be one of common.metrics.MetricsSpec.
    # Default is "BAcc" in BaseEvaluator; here we keep it explicit.
    primary_metric="BAcc",
    # Number of repeated CV rounds.
    # Each round shuffles and resplits the dataset (controlled by random_state).
    n_rounds=5,
    # Number of folds per round.
    n_folds=5,
    # Whether to use StratifiedKFold (recommended for classification).
    stratified=True,
    # Seed controlling CV splitting (not necessarily the estimator).
    random_state=42,
    # Root directory where an experiment-specific subfolder will be created:
    # outputs/rf/<ExperimentName>_<timestamp>_<exp_id>/
    output_dir="outputs/rf",
    # Optional: overwrite experiment name shown in console and used in folder name.
    # If not set, defaults to estimator class name (e.g., RandomForestClassifier).
    experiment_name="RF_Baseline",
    # Artifacts to save.
    # - models/: joblib models per fold
    # - predictions/: y_true, y_pred, y_scores per fold (JSON)
    # - visualizations/: plots (PNG)
    save_models=True,
    save_predictions=True,
    save_visualizations=True,
    # If True, model loggers (LoggingNamespaced) will also stream to console.
    # For pure sklearn baselines, typically keep False.
    verbose=False,
)
