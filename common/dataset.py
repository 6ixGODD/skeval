from __future__ import annotations

import os
import typing as t

import joblib
import numpy as np
import numpy.typing as npt


class Dataset:
    """Dataset container for multi-class classification tasks.

    This class provides a simple interface for loading and saving datasets
    in a consistent format for classification experiments.

    Attributes:
        ids: Sample identifiers, shape (n_samples,).
        data: Feature matrix, shape (n_samples, n_features).
        target: Target labels, shape (n_samples,).

    Example::

        ```python
        # Load dataset
        dataset = Dataset.load("data/my_dataset.joblib")
        print(f"Samples: {len(dataset.ids)}")
        print(f"Features: {dataset.data.shape[1]}")
        print(f"Classes: {len(np.unique(dataset.target))}")

        # Create and save dataset
        dataset = Dataset(
            ids=np.array(["sample_1", "sample_2"]),
            data=np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
            target=np.array([0, 1], dtype=np.uint8),
        )
        dataset.dump("data/new_dataset.joblib")
        ```
    """

    __slots__ = ("data", "ids", "target")

    ids: npt.NDArray[np.str_]
    """Sample identifiers, shape (n_samples,)."""

    data: npt.NDArray[np.float32]
    """Feature matrix, shape (n_samples, n_features)."""

    target: npt.NDArray[np.uint8]
    """Target labels, shape (n_samples,)."""

    def __init__(
        self,
        *,
        ids: npt.NDArray[np.str_],
        data: npt.NDArray[np.float32],
        target: npt.NDArray[np.uint8],
    ) -> None:
        """Initialize Dataset.

        Args:
            ids: Sample identifiers, shape (n_samples,).
            data: Feature matrix, shape (n_samples, n_features).
            target: Target labels, shape (n_samples,).
        """
        self.ids = ids
        self.data = data
        self.target = target

    @classmethod
    def deserialize(cls, data: t.Dict[str, t.Any]) -> Dataset:
        """Deserialize dataset from dictionary.

        Args:
            data: Dictionary containing 'ids', 'data', 'target', and 'info' keys.

        Returns:
            Dataset instance.

        Raises:
            ValueError: If required keys are missing from data.
        """
        required_keys = {"ids", "data", "target", "info"}
        if not required_keys.issubset(data.keys()):
            missing = required_keys - data.keys()
            raise ValueError(f"Missing keys in data: {missing}")

        ids = np.array(data["ids"], dtype=np.str_)
        data_array = np.array(data["data"], dtype=np.float32)
        target = np.array(data["target"], dtype=np.uint8)
        return cls(ids=ids, data=data_array, target=target)

    @classmethod
    def load(cls, filepath: t.Union[str, os.PathLike[str]]) -> Dataset:
        """Load dataset from file.

        Args:
            filepath: Path to the joblib file.

        Returns:
            Dataset instance.
        """
        data = joblib.load(filepath)
        return cls.deserialize(data)

    def serialize(self) -> t.Dict[str, t.Any]:
        """Serialize dataset to dictionary.

        Returns:
            Dictionary representation of the dataset.
        """
        return {
            "ids": self.ids.tolist(),
            "data": self.data.tolist(),
            "target": self.target.tolist(),
        }

    def dump(self, filepath: t.Union[str, os.PathLike[str]]) -> None:
        """Save dataset to file.

        Args:
            filepath: Path to save the joblib file.
        """
        joblib.dump(self.serialize(), filepath)
