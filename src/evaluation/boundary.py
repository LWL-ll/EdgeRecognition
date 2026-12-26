"""Boundary evaluation with one-to-one, distance-tolerant matching."""

from dataclasses import dataclass
from math import hypot, isfinite

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class BoundaryCounts:
    """Counts that can be aggregated across images before computing metrics."""

    matched_prediction: int = 0
    prediction_total: int = 0
    matched_reference: int = 0
    reference_total: int = 0

    @property
    def precision(self) -> float:
        return self.matched_prediction / self.prediction_total if self.prediction_total else 1.0

    @property
    def recall(self) -> float:
        return self.matched_reference / self.reference_total if self.reference_total else 1.0

    @property
    def f1(self) -> float:
        precision = self.precision
        recall = self.recall
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    def __add__(self, other: "BoundaryCounts") -> "BoundaryCounts":
        return BoundaryCounts(
            matched_prediction=self.matched_prediction + other.matched_prediction,
            prediction_total=self.prediction_total + other.prediction_total,
            matched_reference=self.matched_reference + other.matched_reference,
            reference_total=self.reference_total + other.reference_total,
        )


def _binary_mask(array: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim != 2 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty two-dimensional edge mask")
    if array.dtype != np.bool_ and not np.all((array == 0) | (array == 1) | (array == 255)):
        raise ValueError(f"{name} must be binary, with nonzero values indicating edges")
    return array.astype(bool, copy=False)


def _match_within_radius(
    prediction_tree: cKDTree, reference_points: np.ndarray, radius: float
) -> np.ndarray:
    prediction_total = prediction_tree.n
    reference_total = len(reference_points)
    matches = np.zeros(prediction_total, dtype=bool)
    candidates = prediction_tree.sparse_distance_matrix(
        cKDTree(reference_points), radius, output_type="coo_matrix"
    )
    if not candidates.nnz:
        return matches

    # A unit-capacity flow network is equivalent to bipartite maximum matching.
    # Prediction vertices precede reference vertices, source and sink.
    source = prediction_total + reference_total
    sink = source + 1
    index_dtype = candidates.row.dtype
    rows = np.concatenate((
        candidates.row,
        np.full(prediction_total, source, dtype=index_dtype),
        np.arange(prediction_total, source, dtype=index_dtype),
    ))
    columns = np.concatenate((
        candidates.col + prediction_total,
        np.arange(prediction_total, dtype=index_dtype),
        np.full(reference_total, sink, dtype=index_dtype),
    ))
    capacities = csr_matrix(
        (np.ones(len(rows), dtype=np.int32), (rows, columns)),
        shape=(sink + 1, sink + 1),
    )
    del candidates, rows, columns
    # Dinic's algorithm computes the exact maximum flow without the long
    # augmenting-path runtimes seen on dense pixel-neighborhood graphs.
    source_flow = maximum_flow(capacities, source, sink, method="dinic").flow.getrow(source)
    matches[source_flow.indices[source_flow.data > 0]] = True
    return matches


def evaluate(
    prediction: np.ndarray,
    annotations: list[np.ndarray],
    tolerance: float = 0.0075,
) -> BoundaryCounts:
    """Find one-to-one matches within tolerance times the image diagonal.

    Precision counts the union of predictions matched by any annotator, and
    recall counts matches over all annotated boundaries. Empty denominators
    produce 1.0, so two empty edge maps also have F1 of 1.0.
    """
    prediction = _binary_mask(prediction, "prediction")
    if not annotations:
        raise ValueError("At least one annotation is required")
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be finite and nonnegative")

    prediction_points = np.argwhere(prediction)
    prediction_total = len(prediction_points)
    matched_predictions = np.zeros(prediction_total, dtype=bool)
    reference_total = 0
    matched_reference = 0
    radius = tolerance * hypot(*prediction.shape)
    prediction_tree = cKDTree(prediction_points) if radius > 0 and prediction_total else None

    for index, annotation in enumerate(annotations):
        annotation = _binary_mask(annotation, f"annotation {index}")
        if annotation.shape != prediction.shape:
            raise ValueError(f"Annotation {index} shape differs from prediction shape")
        reference_points = np.argwhere(annotation)
        reference_total += len(reference_points)

        if not prediction_total or not len(reference_points):
            continue

        if radius < 1:
            matches = annotation[prediction_points[:, 0], prediction_points[:, 1]]
        else:
            matches = _match_within_radius(prediction_tree, reference_points, radius)

        matched_predictions |= matches
        matched_reference += int(np.count_nonzero(matches))

    return BoundaryCounts(
        matched_prediction=int(np.count_nonzero(matched_predictions)),
        prediction_total=prediction_total,
        matched_reference=matched_reference,
        reference_total=reference_total,
    )
