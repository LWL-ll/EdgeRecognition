"""Conservative, probability-guided connection of nearby edge endpoints."""

import math

import cv2
import numpy as np
from scipy.spatial import cKDTree
from skimage.draw import line


_NEIGHBOURS = tuple(
    (dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc
)


def _outward_tangent(mask: np.ndarray, endpoint: np.ndarray) -> np.ndarray:
    """Estimate a tangent by tracing the first few unbranched contour pixels."""
    origin = tuple(int(value) for value in endpoint)
    current = origin
    visited = {origin}
    height, width = mask.shape
    for _ in range(4):
        neighbours = []
        for dr, dc in _NEIGHBOURS:
            row, col = current[0] + dr, current[1] + dc
            if (
                0 <= row < height and 0 <= col < width
                and mask[row, col] and (row, col) not in visited
            ):
                neighbours.append((row, col))
        if len(neighbours) != 1:
            break
        current = neighbours[0]
        visited.add(current)
    tangent = endpoint.astype(np.float64) - np.asarray(current, dtype=np.float64)
    return tangent / np.linalg.norm(tangent)


def _clear_bridge(
    mask: np.ndarray, interior_rows: np.ndarray, interior_cols: np.ndarray,
    first: np.ndarray, second: np.ndarray,
) -> bool:
    """Reject existing edges and neighbouring contours along the bridge interior."""
    if mask[interior_rows, interior_cols].any():
        return False
    height, width = mask.shape
    for dr, dc in _NEIGHBOURS:
        rows, cols = interior_rows + dr, interior_cols + dc
        valid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
        rows, cols = rows[valid], cols[valid]
        endpoints = (
            ((rows == first[0]) & (cols == first[1]))
            | ((rows == second[0]) & (cols == second[1]))
        )
        if np.any(mask[rows, cols] & ~endpoints):
            return False
    return True


def connect_gaps(
    mask: np.ndarray, probability: np.ndarray, max_gap: int,
    max_angle_degrees: float, min_mean_probability: float,
) -> np.ndarray:
    """Join aligned endpoints of distinct eight-connected edge components.

    Short one-pixel bridges are considered in increasing Euclidean distance
    order. Each accepted bridge consumes its two endpoints and must have enough
    mean probability support on its interior to be retained.
    """
    if mask.ndim != 2 or mask.dtype != np.bool_ or not mask.size:
        raise ValueError("mask must be a nonempty two-dimensional boolean array.")
    if probability.shape != mask.shape or probability.dtype != np.float32:
        raise ValueError("probability must be a float32 array matching the mask shape.")
    if isinstance(max_gap, (bool, np.bool_)) or not isinstance(max_gap, (int, np.integer)) or max_gap < 0:
        raise ValueError("max_gap must be a nonnegative integer.")
    if not math.isfinite(max_angle_degrees) or not 0 <= max_angle_degrees <= 90:
        raise ValueError("max_angle_degrees must be in [0, 90].")
    if not math.isfinite(min_mean_probability) or not 0 <= min_mean_probability <= 1:
        raise ValueError("min_mean_probability must be in [0, 1].")

    result = mask.copy()
    if max_gap <= 1:
        return result

    binary = mask.astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0
    degree = cv2.filter2D(binary, -1, kernel, borderType=cv2.BORDER_CONSTANT)
    endpoints = np.argwhere(mask & (degree == 1))
    if len(endpoints) < 2:
        return result

    component_count, labels = cv2.connectedComponents(binary, connectivity=8)
    component_ids = labels[tuple(endpoints.T)]
    pairs = cKDTree(endpoints).query_pairs(max_gap, output_type="ndarray")
    pairs = pairs[component_ids[pairs[:, 0]] != component_ids[pairs[:, 1]]]
    if not len(pairs):
        return result

    tangents = np.stack([_outward_tangent(mask, point) for point in endpoints])
    displacement = endpoints[pairs[:, 1]] - endpoints[pairs[:, 0]]
    distances = np.linalg.norm(displacement, axis=1)
    directions = displacement / distances[:, None]
    cosine_limit = math.cos(math.radians(max_angle_degrees)) - 1e-12
    aligned = (
        (np.einsum("ij,ij->i", tangents[pairs[:, 0]], directions) >= cosine_limit)
        & (np.einsum("ij,ij->i", tangents[pairs[:, 1]], -directions) >= cosine_limit)
    )
    pairs, distances = pairs[aligned], distances[aligned]
    ordering = np.lexsort((pairs[:, 1], pairs[:, 0], distances))
    used = np.zeros(len(endpoints), dtype=bool)
    parents = np.arange(component_count)

    def root(component: int) -> int:
        while parents[component] != component:
            parents[component] = parents[parents[component]]
            component = parents[component]
        return component

    for pair_index in ordering:
        first_index, second_index = pairs[pair_index]
        if used[first_index] or used[second_index]:
            continue
        first_component, second_component = root(component_ids[first_index]), root(component_ids[second_index])
        if first_component == second_component:
            continue
        first, second = endpoints[first_index], endpoints[second_index]
        rows, cols = line(*first, *second)
        interior_rows, interior_cols = rows[1:-1], cols[1:-1]
        if not len(interior_rows):
            continue
        support = probability[interior_rows, interior_cols]
        if not np.isfinite(support).all() or float(support.mean()) < min_mean_probability:
            continue
        if not _clear_bridge(result, interior_rows, interior_cols, first, second):
            continue
        result[interior_rows, interior_cols] = True
        used[first_index] = used[second_index] = True
        parents[second_component] = first_component

    return result
