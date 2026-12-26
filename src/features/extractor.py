"""Pixel-level features for classical supervised edge recognition."""

from collections.abc import Iterator
from dataclasses import dataclass
from math import ceil

import cv2
import numpy as np
from skimage.feature import local_binary_pattern

from src.detectors.traditional import detect


@dataclass(frozen=True)
class FeatureResult:
    values: np.ndarray
    names: tuple[str, ...]
    groups: tuple[str, ...]


def _grayscale(image_bgr: np.ndarray) -> np.ndarray:
    if (
        image_bgr.dtype != np.uint8
        or image_bgr.ndim != 3
        or image_bgr.shape[2] != 3
        or image_bgr.size == 0
    ):
        raise ValueError("Expected a nonempty uint8 BGR image with three channels.")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)


def _sobel(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # The fixed Sobel scale keeps the original contrast differences across images.
    dx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    dy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    return dx, dy


def gradient_magnitude(image_bgr: np.ndarray) -> np.ndarray:
    """Return the same normalized grayscale gradient used in the feature set."""
    gray = _grayscale(image_bgr).astype(np.float32) / np.float32(255.0)
    return cv2.magnitude(*_sobel(gray))


def _smooth(image: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma)


def _local_mean(image: np.ndarray, window: int) -> np.ndarray:
    return cv2.boxFilter(
        image, cv2.CV_32F, (window, window), normalize=True
    )


def _feature_names(config: dict) -> dict[str, tuple[str, ...]]:
    return {
        "gradient": (
            "gradient_magnitude",
            "gradient_sin2theta",
            "gradient_cos2theta",
        ),
        "color": (
            "lab_l_gradient",
            "lab_a_gradient",
            "lab_b_gradient",
        ),
        "second_order": ("laplacian_magnitude",),
        "texture": tuple(
            f"lbp_hist_{index}" for index in range(config["lbp_points"] + 2)
        ),
        "statistics": ("local_mean", "local_variance"),
        "structure": ("structure_energy", "structure_coherence"),
        "multiscale": tuple(
            f"multiscale_gradient_sigma_{float(sigma):g}"
            for sigma in config["multiscale_sigmas"]
        ),
        "canny": ("canny_edge",),
    }


def _feature_maps(
    group: str,
    image_bgr: np.ndarray,
    gray_u8: np.ndarray,
    gray: np.ndarray,
    config: dict,
    gradients: tuple[np.ndarray, np.ndarray] | None,
) -> Iterator[np.ndarray]:
    if group == "gradient":
        dx, dy = gradients
        magnitude = cv2.magnitude(dx, dy)
        squared = dx * dx + dy * dy
        # Double-angle encoding represents an unoriented edge direction.
        sin2theta = np.divide(
            2.0 * dx * dy, squared, out=np.zeros_like(dx), where=squared > 0
        )
        cos2theta = np.divide(
            dx * dx - dy * dy, squared,
            out=np.zeros_like(dx), where=squared > 0
        )
        yield magnitude
        yield sin2theta
        yield cos2theta
    elif group == "color":
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        for channel in cv2.split(lab):
            normalized = channel.astype(np.float32) / np.float32(255.0)
            yield cv2.magnitude(*_sobel(normalized))
    elif group == "second_order":
        blurred = _smooth(gray, config["laplacian_sigma"])
        response = cv2.Laplacian(blurred, cv2.CV_32F, ksize=1, scale=0.25)
        yield np.abs(response)
    elif group == "texture":
        points = config["lbp_points"]
        radius = config["lbp_radius"]
        window = config["lbp_window"]
        padding = ceil(radius)
        # Reflective padding keeps the histogram defined at image borders.
        padded = cv2.copyMakeBorder(
            gray_u8, padding, padding, padding, padding, cv2.BORDER_REFLECT_101
        )
        lbp = local_binary_pattern(padded, points, radius, method="uniform")
        lbp = lbp[padding:padding + gray.shape[0], padding:padding + gray.shape[1]]
        for index in range(points + 2):
            yield _local_mean((lbp == index).astype(np.float32), window)
    elif group == "statistics":
        window = config["statistics_window"]
        mean = _local_mean(gray, window)
        mean_squared = _local_mean(gray * gray, window)
        yield mean
        yield np.maximum(mean_squared - mean * mean, 0.0)
    elif group == "structure":
        dx, dy = gradients
        sigma = config["structure_sigma"]
        jxx = _smooth(dx * dx, sigma)
        jyy = _smooth(dy * dy, sigma)
        jxy = _smooth(dx * dy, sigma)
        energy = jxx + jyy
        eigenvalue_gap = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy)
        coherence = np.divide(
            eigenvalue_gap, energy,
            out=np.zeros_like(energy), where=energy > 0
        )
        yield energy
        yield np.clip(coherence, 0.0, 1.0)
    elif group == "multiscale":
        for sigma in config["multiscale_sigmas"]:
            yield cv2.magnitude(*_sobel(_smooth(gray, sigma)))
    elif group == "canny":
        yield detect(gray_u8, "canny", config["canny"])


def extract_features(
    image_bgr: np.ndarray,
    config: dict,
    coordinates: np.ndarray | None = None,
    groups: tuple[str, ...] | None = None,
) -> FeatureResult:
    """Extract features in canonical group order for an image or selected pixels.

    Intensities are divided by 255 and derivative operators use fixed scales.
    No per-image normalization or dataset-dependent fitting is performed.
    Coordinates, when supplied, are integer (row, column) pairs.
    """
    gray_u8 = _grayscale(image_bgr)
    gray = gray_u8.astype(np.float32) / np.float32(255.0)
    height, width = gray.shape
    names_by_group = _feature_names(config)
    requested = set(names_by_group) if groups is None else set(groups)
    if not requested or requested - names_by_group.keys():
        raise ValueError("Feature groups must be a nonempty subset of the available groups.")
    selected = tuple(group for group in names_by_group if group in requested)
    names = tuple(name for group in selected for name in names_by_group[group])
    feature_groups = tuple(
        group for group in selected for _ in names_by_group[group]
    )

    if coordinates is None:
        values = np.empty((height, width, len(names)), dtype=np.float32)
    else:
        coordinates = np.asarray(coordinates)
        if (
            coordinates.ndim != 2
            or coordinates.shape[1] != 2
            or not np.issubdtype(coordinates.dtype, np.integer)
        ):
            raise ValueError("Coordinates must be an integer array with shape (N, 2).")
        rows, columns = coordinates.T
        if (
            np.any(rows < 0) or np.any(rows >= height)
            or np.any(columns < 0) or np.any(columns >= width)
        ):
            raise ValueError("Coordinates are outside the image.")
        values = np.empty((len(coordinates), len(names)), dtype=np.float32)

    gradients = _sobel(gray) if {"gradient", "structure"} & requested else None
    feature_index = 0
    for group in selected:
        for channel in _feature_maps(group, image_bgr, gray_u8, gray, config, gradients):
            if coordinates is None:
                values[..., feature_index] = channel
            else:
                values[:, feature_index] = channel[rows, columns]
            feature_index += 1
    return FeatureResult(values, names, feature_groups)
