"""Construct reproducible, disjoint training pixel samples from edge annotations."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt


SAMPLE_TYPE_NAMES = {0: "positive", 1: "ordinary_negative", 2: "hard_negative"}


@dataclass(frozen=True)
class PixelSamples:
    coordinates: np.ndarray
    labels: np.ndarray
    sample_types: np.ndarray
    positive_available: int
    ordinary_negative_available: int
    hard_negative_available: int
    hard_threshold: float | None


def sample_pixels(
    annotations: list[np.ndarray],
    gradient: np.ndarray,
    rng: np.random.Generator,
    config: dict,
) -> PixelSamples:
    """Sample positives and ordinary/hard negatives without replacement."""
    gradient = np.asarray(gradient)
    if gradient.ndim != 2 or gradient.size == 0:
        raise ValueError("Gradient must be a nonempty two-dimensional array.")
    if not np.all(np.isfinite(gradient)) or np.any(gradient < 0):
        raise ValueError("Gradient must contain finite, nonnegative magnitudes.")
    if not annotations or any(np.shape(annotation) != gradient.shape for annotation in annotations):
        raise ValueError("Provide at least one annotation matching the gradient shape.")

    positive_limit = config["positive_per_image"]
    negative_ratio = config["negative_ratio"]
    hard_fraction = config["hard_negative_fraction"]
    exclusion = config["negative_exclusion_pixels"]
    quantile = config["hard_gradient_quantile"]
    if not isinstance(positive_limit, (int, np.integer)) or positive_limit < 0:
        raise ValueError("positive_per_image must be a nonnegative integer.")
    if not np.isfinite(negative_ratio) or negative_ratio < 0:
        raise ValueError("negative_ratio must be finite and nonnegative.")
    if not 0 <= hard_fraction <= 1:
        raise ValueError("hard_negative_fraction must be in [0, 1].")
    if not np.isfinite(exclusion) or exclusion < 0:
        raise ValueError("negative_exclusion_pixels must be finite and nonnegative.")
    if not 0 <= quantile <= 1:
        raise ValueError("hard_gradient_quantile must be in [0, 1].")

    positive = np.logical_or.reduce([np.asarray(annotation, dtype=bool) for annotation in annotations])
    eligible_negative = ~positive
    if exclusion > 0 and np.any(positive):
        eligible_negative &= distance_transform_edt(eligible_negative) > exclusion

    nonzero_negative_gradients = gradient[eligible_negative & (gradient > 0)]
    hard_threshold = (
        float(np.quantile(nonzero_negative_gradients, quantile))
        if nonzero_negative_gradients.size else None
    )
    hard_negative = np.zeros_like(eligible_negative)
    if hard_threshold is not None:
        hard_negative = eligible_negative & (gradient > 0) & (gradient >= hard_threshold)
    ordinary_negative = eligible_negative & ~hard_negative

    positive_pool = np.flatnonzero(positive)
    ordinary_pool = np.flatnonzero(ordinary_negative)
    hard_pool = np.flatnonzero(hard_negative)
    positive_count = min(positive_limit, len(positive_pool))
    negative_count = min(
        int(round(positive_count * negative_ratio)),
        len(ordinary_pool) + len(hard_pool),
    )
    hard_count = min(int(round(negative_count * hard_fraction)), len(hard_pool))
    ordinary_count = min(negative_count - hard_count, len(ordinary_pool))
    # Backfill from the other disjoint pool when either requested quota is unavailable.
    hard_count = min(negative_count - ordinary_count, len(hard_pool))

    flat_indices = np.concatenate([
        rng.choice(positive_pool, size=positive_count, replace=False),
        rng.choice(ordinary_pool, size=ordinary_count, replace=False),
        rng.choice(hard_pool, size=hard_count, replace=False),
    ])
    coordinates = np.column_stack(np.unravel_index(flat_indices, gradient.shape)).astype(np.int32)
    sample_types = np.repeat(
        np.array([0, 1, 2], dtype=np.uint8),
        [positive_count, ordinary_count, hard_count],
    )
    return PixelSamples(
        coordinates=coordinates,
        labels=(sample_types == 0).astype(np.uint8),
        sample_types=sample_types,
        positive_available=len(positive_pool),
        ordinary_negative_available=len(ordinary_pool),
        hard_negative_available=len(hard_pool),
        hard_threshold=hard_threshold,
    )
