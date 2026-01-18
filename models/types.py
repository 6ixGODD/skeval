from __future__ import annotations

import typing as t

import numpy as np
import numpy.typing as npt


@t.runtime_checkable
class Estimator(t.Protocol):
    """Protocol defining the interface for estimators.

    Methods:
        fit: Train the model on labelled data.
        predict: Predict class labels for samples.
        predict_proba: Predict class probabilities for samples.

    Example:
        ```python
        from sklearn.ensemble import RandomForestClassifier
        from metalink.types import Estimator

        # RandomForestClassifier conforms to Estimator protocol
        clf: Estimator = RandomForestClassifier(n_estimators=100)
        assert isinstance(clf, Estimator)  # True at runtime
        ```
    """

    def fit(self, X: npt.NDArray[t.Any], y: npt.NDArray[np.int_]):
        """Fit the estimator to training data.

        Args:
            X: Training features of shape `(n_samples, n_features)`.
            y: Training labels of shape `(n_samples,)` for binary/multiclass
                or `(n_samples, n_labels)` for multi-label classification.
        """

    def predict(self, X: npt.NDArray[t.Any]) -> npt.NDArray[np.uint8]:
        """Predict class labels for samples.

        Args:
            X: Features of shape `(n_samples, n_features)`.

        Returns:
            Predicted labels of shape `(n_samples,)` or `(n_samples, n_labels)`.
        """

    def predict_proba(self, X: npt.NDArray[t.Any]) -> npt.NDArray[np.float32]:
        """Predict class probabilities for samples.

        Args:
            X: Features of shape `(n_samples, n_features)`.

        Returns:
            Predicted probabilities of shape `(n_samples, n_classes)`.
            For binary classification, column 0 is `P(y=0)` and column 1 is
            `P(y=1)`.
        """


@t.runtime_checkable
class LoggingNamespaced(t.Protocol):
    """Protocol for framework-level logging namespace declaration.

    Classes implementing this protocol MUST define a class-level
    ``__logging_namespace__`` attribute.

    This namespace is a dot-separated hierarchical identifier used by
    the logging infrastructure to route, group, and persist logs, e.g.:

        - "ml.estimator"
        - "ml.estimator.random_forest"
        - "ml.training.loop"
        - "research.experiment.ablation"

    Notes:
        - This is a convention-based framework hook, not a runtime value.
        - The namespace SHOULD be stable and class-scoped.
        - The namespace MUST NOT depend on instance state.
    """

    __logging_namespace__: t.ClassVar[str]
