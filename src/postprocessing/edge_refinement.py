"""Refine probability maps into thin, connected binary edge masks."""

from math import ceil, hypot

import cv2
import numpy as np

from src.postprocessing.nms import non_maximum_suppression


def prepare_score_map(
    image_bgr: np.ndarray,
    probability: np.ndarray,
    method: str,
    nms_sigma: float = 1.0,
    nms_step: float = 1.0,
) -> np.ndarray:
    """Prepare scores once for candidates sharing an NMS method."""
    if method == "none":
        probability = np.asarray(probability, dtype=np.float32)
        if probability.ndim != 2 or not probability.size or probability.shape != image_bgr.shape[:2]:
            raise ValueError("Probability must be a nonempty map matching the image.")
        if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
            raise ValueError("Probability must contain finite [0, 1] values.")
        return probability
    return non_maximum_suppression(image_bgr, probability, method, nms_sigma, nms_step)


def _hysteresis(scores: np.ndarray, high: float, low: float) -> np.ndarray:
    strong = scores >= high
    if low == high or not strong.any():
        return strong
    weak = scores >= low
    count, labels = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[np.unique(labels[strong])] = True
    keep[0] = False
    return keep[labels]


def _filter_components(mask: np.ndarray, minimum_pixels: int) -> np.ndarray:
    if minimum_pixels <= 1 or not mask.any():
        return mask
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8,
    )
    keep = stats[:, cv2.CC_STAT_AREA] >= minimum_pixels
    keep[0] = False
    return keep[labels]


def refine_from_scores(
    scores: np.ndarray,
    raw_probability: np.ndarray,
    settings: dict,
    options: dict,
) -> np.ndarray:
    """Apply thresholds, component filtering and optional local gap connection."""
    if scores.ndim != 2 or not scores.size or raw_probability.shape != scores.shape:
        raise ValueError("Score and probability maps must be nonempty and have equal shapes.")
    high = float(settings["high_threshold"])
    low_ratio = float(settings["low_ratio"])
    component_ratio = float(settings["min_component_ratio"])
    gap_ratio = float(settings["max_gap_ratio"])
    if not 0 < high <= 1 or not 0 < low_ratio <= 1:
        raise ValueError("High threshold and low ratio must be in (0, 1].")
    if (
        not np.isfinite(component_ratio) or component_ratio < 0
        or not np.isfinite(gap_ratio) or gap_ratio < 0
    ):
        raise ValueError("Component and gap ratios must be finite and nonnegative.")

    diagonal = hypot(*scores.shape)
    low = high * low_ratio
    mask = _hysteresis(scores, high, low)
    mask = _filter_components(mask, ceil(diagonal * component_ratio))
    if gap_ratio > 0 and mask.any():
        from src.postprocessing.gap_connection import connect_gaps

        mask = connect_gaps(
            mask, raw_probability, ceil(diagonal * gap_ratio),
            float(options.get("gap_angle_degrees", 35.0)),
            low * float(options.get("gap_probability_ratio", 0.8)),
        )
    return mask


def refine_edges(
    image_bgr: np.ndarray,
    probability: np.ndarray,
    settings: dict,
    options: dict,
) -> np.ndarray:
    """Compute optional NMS and run the complete refinement pipeline."""
    scores = prepare_score_map(
        image_bgr, probability, settings["nms_method"],
        float(options.get("nms_sigma", 1.0)), float(options.get("nms_step", 1.0)),
    )
    return refine_from_scores(scores, probability, settings, options)
