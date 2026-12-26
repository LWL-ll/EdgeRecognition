"""Image-grouped model and feature selection using sampled training pixels."""

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from time import perf_counter
import json

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits


ALGORITHMS = ("logistic_regression", "linear_svm", "random_forest")


@dataclass(frozen=True)
class TrainingData:
    X: np.ndarray
    y: np.ndarray
    sample_types: np.ndarray
    image_index: np.ndarray
    image_ids: tuple[str, ...]
    feature_names: tuple[str, ...]
    feature_groups: tuple[str, ...]
    sample_config: dict


@dataclass(frozen=True)
class TrainingExperiments:
    feature_rows: list[dict]
    pca_rows: list[dict]
    ratio_rows: list[dict]
    hyperparameter_rows: list[dict]
    selected_parameters: dict[str, dict]
    tuning_groups: tuple[int, ...]
    heldout_groups: tuple[int, ...]
    tuning_samples: int
    heldout_samples: int


def load_training_data(path: Path, limit_images: int | None = None) -> TrainingData:
    """Load the BIPED training split, optionally retaining its first image groups."""
    if limit_images is not None and limit_images <= 0:
        raise ValueError("The image limit must be positive.")
    with np.load(path, allow_pickle=False) as archive:
        if archive["dataset"].item() != "biped" or archive["split"].item() != "train":
            raise ValueError("Model development requires BIPED training-split samples.")
        X = archive["X"]
        y = archive["y"]
        types = archive["sample_types"]
        image_index = archive["image_index"]
        image_ids = tuple(archive["image_ids"].tolist())
        feature_names = tuple(archive["feature_names"].tolist())
        feature_groups = tuple(archive["feature_groups"].tolist())
        sample_config = json.loads(archive["config_json"].item())

    if (
        X.ndim != 2 or X.shape[1] != 25 or X.dtype != np.float32
        or not np.isfinite(X).all()
        or len(feature_names) != 25 or len(set(feature_names)) != 25
        or len(feature_groups) != 25
    ):
        raise ValueError("Expected 25 finite float32 features with a valid feature schema.")
    if y.shape != (len(X),) or types.shape != y.shape or image_index.shape != y.shape:
        raise ValueError("Training arrays must have the same pixel count.")
    if not np.all(np.isin(types, (0, 1, 2))) or not np.array_equal(y, types == 0):
        raise ValueError("Sample types and binary labels disagree.")
    if (
        not np.issubdtype(image_index.dtype, np.integer) or not len(image_index)
        or np.any(image_index < 0) or np.any(image_index >= len(image_ids))
        or len(set(image_ids)) != len(image_ids)
    ):
        raise ValueError("Invalid image-group metadata.")
    if limit_images is not None:
        image_ids = image_ids[:limit_images]
        selected = image_index < len(image_ids)
        X, y, types, image_index = X[selected], y[selected], types[selected], image_index[selected]
    if len(np.unique(y)) != 2 or len(np.unique(image_index)) < 2:
        raise ValueError("Training requires both classes and multiple image groups.")
    return TrainingData(X, y, types, image_index, image_ids, feature_names, feature_groups, sample_config)


def grouped_indices(data: TrainingData, config: dict) -> tuple[np.ndarray, np.ndarray]:
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=config["group_holdout_fraction"], random_state=config["seed"],
    )
    training, heldout = next(splitter.split(data.X, data.y, data.image_index))
    if len(np.unique(data.y[training])) != 2 or len(np.unique(data.y[heldout])) != 2:
        raise ValueError("The image-group split must retain both classes in each partition.")
    return training, heldout


def tuning_indices(data: TrainingData, training: np.ndarray, config: dict) -> np.ndarray:
    cap = int(config["tuning_samples_per_image"])
    if cap < 3:
        raise ValueError("tuning_samples_per_image must be at least three.")
    quotas = [cap // 3 + (code < cap % 3) for code in range(3)]
    rng = np.random.default_rng(config["seed"])
    selected = []
    for group in np.unique(data.image_index[training]):
        indices = training[data.image_index[training] == group]
        for code, count in enumerate(quotas):
            pool = indices[data.sample_types[indices] == code]
            selected.extend(rng.choice(pool, min(count, len(pool)), replace=False))
    return np.sort(np.asarray(selected, dtype=np.int64))


def ratio_indices(data: TrainingData, training: np.ndarray, ratio: float, seed: int) -> np.ndarray:
    """Retain positives and use nested ordinary/hard-negative subsets per image."""
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError("Negative ratios must be positive.")
    rng = np.random.default_rng(seed)
    selected = []
    for group in np.unique(data.image_index[training]):
        indices = training[data.image_index[training] == group]
        positives = indices[data.sample_types[indices] == 0]
        ordinary = rng.permutation(indices[data.sample_types[indices] == 1])
        hard = rng.permutation(indices[data.sample_types[indices] == 2])
        target = min(round(len(positives) * ratio), len(ordinary) + len(hard))
        ordinary_count = min((target + 1) // 2, len(ordinary))
        hard_count = min(target - ordinary_count, len(hard))
        ordinary_count = min(target - hard_count, len(ordinary))
        selected.extend(positives)
        selected.extend(ordinary[:ordinary_count])
        selected.extend(hard[:hard_count])
    return np.sort(np.asarray(selected, dtype=np.int64))


def make_model(algorithm: str, parameters: dict, config: dict, pca_components: int | None = None):
    seed = config["seed"]
    if algorithm == "random_forest":
        return RandomForestClassifier(
            **parameters, random_state=seed, n_jobs=config["n_jobs"], max_features="sqrt",
        )
    if algorithm == "logistic_regression":
        # Keep the conventional C grid in experiment metadata while using the
        # current sklearn regularization parameter, alpha = 1 / C.
        estimator = LogisticRegression(alpha=1.0 / parameters["C"], max_iter=500, random_state=seed)
    elif algorithm == "linear_svm":
        estimator = LinearSVC(**parameters, dual=False, max_iter=5000, random_state=seed)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    steps = [("scale", StandardScaler())]
    if pca_components is not None:
        steps.append(("pca", PCA(n_components=pca_components, svd_solver="full")))
    steps.append(("model", estimator))
    return Pipeline(steps)


def parameter_candidates(grid: dict | list[dict]) -> list[dict]:
    if isinstance(grid, list):
        return [dict(parameters) for parameters in grid]
    keys = list(grid)
    return [dict(zip(keys, values)) for values in product(*(grid[key] for key in keys))]


def evaluate_candidate(
    data: TrainingData,
    training: np.ndarray,
    heldout: np.ndarray,
    columns: np.ndarray,
    candidate_id: str,
    algorithm: str,
    parameters: dict,
    config: dict,
    pca_components: int | None = None,
) -> dict:
    model = make_model(algorithm, parameters, config, pca_components)
    X_train, X_test = data.X[np.ix_(training, columns)], data.X[np.ix_(heldout, columns)]
    y_train, y_test = data.y[training], data.y[heldout]
    if len(np.unique(y_train)) != 2:
        raise ValueError("A sampled training partition must include both classes.")
    with threadpool_limits(limits=1, user_api="blas"):
        start = perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = perf_counter() - start
        if algorithm == "linear_svm":
            scores = model.decision_function(X_test)
            predicted = scores >= 0
        else:
            scores = model.predict_proba(X_test)[:, 1]
            predicted = scores >= 0.5
    result = {
        "candidate_id": candidate_id,
        "algorithm": algorithm,
        "parameters": dict(parameters),
        "feature_count": len(columns) if pca_components is None else pca_components,
        "training_samples": len(training),
        "heldout_samples": len(heldout),
        "precision": float(precision_score(y_test, predicted, zero_division=0)),
        "recall": float(recall_score(y_test, predicted, zero_division=0)),
        "f1": float(f1_score(y_test, predicted, zero_division=0)),
        "ap": float(average_precision_score(y_test, scores)),
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "fit_seconds": fit_seconds,
    }
    print(f"{candidate_id}: AP={result['ap']:.4f}, F1={result['f1']:.4f}, fit={fit_seconds:.2f}s", flush=True)
    return result


def run_training_experiments(data: TrainingData, config: dict) -> TrainingExperiments:
    full_training, heldout = grouped_indices(data, config)
    training = tuning_indices(data, full_training, config)
    full_columns = np.arange(data.X.shape[1])
    feature_groups = np.asarray(data.feature_groups)

    def logistic(candidate_id, columns, indices=training, components=None):
        return evaluate_candidate(
            data, indices, heldout, columns, candidate_id, "logistic_regression",
            {"C": 1.0}, config, components,
        )

    feature_rows = []
    for group in dict.fromkeys(data.feature_groups):
        row = logistic(f"group_{group}", np.flatnonzero(feature_groups == group))
        feature_rows.append({**row, "experiment": "single_group"})
    multiscale = np.flatnonzero(feature_groups == "multiscale")
    for column in multiscale:
        row = logistic(data.feature_names[column], np.asarray([column]))
        feature_rows.append({**row, "experiment": "scale"})
    row = logistic("multiscale_all", multiscale)
    feature_rows.append({**row, "experiment": "scale"})
    for candidate, columns in (
        ("gradient_color", np.flatnonzero(np.isin(feature_groups, ("gradient", "color")))),
        ("all_features", full_columns),
        ("without_canny", np.flatnonzero(feature_groups != "canny")),
    ):
        row = logistic(candidate, columns)
        feature_rows.append({**row, "experiment": "fusion"})

    baseline = next(row for row in feature_rows if row["candidate_id"] == "all_features").copy()
    baseline.pop("experiment")
    pca_rows = [{**baseline, "candidate_id": "pca_none", "pca_components": len(full_columns)}]
    for components in config["pca_components"]:
        row = logistic(f"pca_{components}", full_columns, components=components)
        row["parameters"]["pca_components"] = components
        pca_rows.append({**row, "pca_components": components})

    ratio_rows = []
    for ratio in config["negative_ratios"]:
        indices = ratio_indices(data, training, ratio, config["seed"])
        row = logistic(f"ratio_{ratio:g}", full_columns, indices=indices)
        row["parameters"]["negative_ratio"] = ratio
        ratio_rows.append({**row, "negative_ratio": ratio})

    hyperparameter_rows = []
    selected_parameters = {}
    for algorithm in ALGORITHMS:
        candidates = parameter_candidates(config["parameter_grid"][algorithm])
        rows = []
        for number, parameters in enumerate(candidates, 1):
            rows.append(evaluate_candidate(
                data, training, heldout, full_columns, f"{algorithm}_{number:02d}",
                algorithm, parameters, config,
            ))
        if not rows:
            raise ValueError(f"No parameter candidates for {algorithm}.")
        selected = max(rows, key=lambda row: row["ap"])
        selected_parameters[algorithm] = selected["parameters"]
        hyperparameter_rows.extend(rows)

    return TrainingExperiments(
        feature_rows, pca_rows, ratio_rows, hyperparameter_rows, selected_parameters,
        tuple(int(group) for group in np.unique(data.image_index[full_training])),
        tuple(int(group) for group in np.unique(data.image_index[heldout])),
        len(training), len(heldout),
    )


def fit_final_model(data: TrainingData, algorithm: str, parameters: dict, config: dict):
    """Retrain selected parameters on every selected training image."""
    model = make_model(algorithm, parameters, config)
    if algorithm == "linear_svm":
        folds = config["calibration_folds"]
        if folds > len(np.unique(data.image_index)):
            raise ValueError("SVM calibration needs at least one image group per fold.")
        cv = list(GroupKFold(n_splits=folds).split(data.X, data.y, data.image_index))
        model = CalibratedClassifierCV(model, method="sigmoid", cv=cv, ensemble=False)
    with threadpool_limits(limits=1, user_api="blas"):
        start = perf_counter()
        model.fit(data.X, data.y)
        fit_seconds = perf_counter() - start
    return model, fit_seconds
