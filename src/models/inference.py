"""Load consistent model checkpoints and produce dense edge probability maps."""

from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

from src.features.extractor import extract_features


ALGORITHMS = ("logistic_regression", "linear_svm", "random_forest")
REQUIRED_FIELDS = {
    "algorithm", "model", "feature_names", "feature_groups", "feature_config",
    "dataset", "selected_parameters", "training_image_count", "training_samples",
    "training_config",
}


def _positive_class_index(model) -> int:
    classes = np.asarray(model.classes_)
    if classes.shape != (2,) or set(classes.tolist()) != {0, 1}:
        raise ValueError("Model classes must be the binary labels 0 and 1.")
    return int(np.flatnonzero(classes == 1)[0])


def _validate_bundles(bundles: dict[str, dict]) -> dict:
    if not bundles:
        raise ValueError("At least one model bundle is required.")

    reference = None
    for algorithm, bundle in bundles.items():
        if algorithm not in ALGORITHMS or not isinstance(bundle, dict):
            raise ValueError(f"Invalid model bundle: {algorithm}")
        if REQUIRED_FIELDS - bundle.keys() or bundle["algorithm"] != algorithm:
            raise ValueError(f"Missing or inconsistent checkpoint fields for {algorithm}")
        names = bundle["feature_names"]
        groups = bundle["feature_groups"]
        if (
            not isinstance(names, tuple) or not isinstance(groups, tuple)
            or not names or len(names) != len(groups)
            or not all(isinstance(name, str) and name for name in names + groups)
            or len(set(names)) != len(names)
        ):
            raise ValueError(f"Invalid feature schema for {algorithm}")
        if (
            bundle["dataset"] != "biped"
            or not isinstance(bundle["feature_config"], dict)
            or not isinstance(bundle["training_config"], dict)
            or not isinstance(bundle["selected_parameters"], dict)
        ):
            raise ValueError(f"Invalid training metadata for {algorithm}")
        for field in ("training_image_count", "training_samples"):
            value = bundle[field]
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value <= 0
            ):
                raise ValueError(f"Invalid {field} for {algorithm}")

        model = bundle["model"]
        if not callable(getattr(model, "predict_proba", None)) or not hasattr(model, "classes_"):
            raise ValueError(f"{algorithm} must expose predict_proba and classes_.")
        _positive_class_index(model)
        if getattr(model, "n_features_in_", None) != len(names):
            raise ValueError(f"Model feature dimension mismatch for {algorithm}")

        if reference is None:
            reference = bundle
        else:
            shared_fields = (
                "feature_names", "feature_groups", "feature_config", "dataset",
                "training_image_count", "training_samples", "training_config",
            )
            if any(bundle[field] != reference[field] for field in shared_fields):
                raise ValueError(f"Checkpoint schema or training configuration mismatch: {algorithm}")
    return reference


def load_model_bundles(model_dir: Path) -> dict[str, dict]:
    """Load the three classifiers from one training run and verify their schema."""
    model_dir = Path(model_dir)
    bundles = {
        algorithm: joblib.load(model_dir / f"{algorithm}.joblib")
        for algorithm in ALGORITHMS
    }
    _validate_bundles(bundles)
    return bundles


def predict_probabilities(
    image_bgr: np.ndarray,
    bundles: dict[str, dict],
    batch_size: int,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Return positive-class probability maps and detection times in seconds.

    Each model's reported time includes the shared feature extraction and that
    model's own batched inference, making time comparable to standalone use.
    """
    if (
        isinstance(batch_size, (bool, np.bool_))
        or not isinstance(batch_size, (int, np.integer))
        or batch_size <= 0
    ):
        raise ValueError("batch_size must be a positive integer.")

    reference = _validate_bundles(bundles)
    start = perf_counter()
    features = extract_features(image_bgr, reference["feature_config"])
    feature_time = perf_counter() - start
    if (
        features.names != reference["feature_names"]
        or features.groups != reference["feature_groups"]
    ):
        raise ValueError("Extracted feature schema differs from the model schema.")

    height, width, dimension = features.values.shape
    X = features.values.reshape(-1, dimension)
    probabilities = {}
    elapsed = {}
    for algorithm, bundle in bundles.items():
        model = bundle["model"]
        positive_index = _positive_class_index(model)
        values = np.empty(len(X), dtype=np.float32)
        start = perf_counter()
        for offset in range(0, len(X), batch_size):
            end = min(offset + batch_size, len(X))
            batch = np.asarray(model.predict_proba(X[offset:end]))
            if batch.shape != (end - offset, 2):
                raise ValueError(f"Invalid predict_proba output shape for {algorithm}")
            positive = batch[:, positive_index]
            if not np.isfinite(positive).all() or np.any((positive < 0) | (positive > 1)):
                raise ValueError(f"Invalid probability values from {algorithm}")
            values[offset:end] = positive
        elapsed[algorithm] = feature_time + (perf_counter() - start)
        probabilities[algorithm] = values.reshape(height, width)
    return probabilities, elapsed
