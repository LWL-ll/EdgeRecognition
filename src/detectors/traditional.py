"""Traditional edge detectors returning boolean edge masks."""

import cv2
import numpy as np


def _threshold_response(response: np.ndarray, threshold: float) -> np.ndarray:
    if not 0 <= threshold <= 1:
        raise ValueError("Relative threshold must be between 0 and 1.")

    maximum = float(response.max())
    if maximum == 0:
        return np.zeros(response.shape, dtype=bool)

    return (response > 0) & (response >= threshold * maximum)


def _smooth(gray: np.ndarray, sigma: float) -> np.ndarray:
    if sigma < 0:
        raise ValueError("Gaussian sigma must be nonnegative.")
    if sigma == 0:
        return gray

    return cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)


def _sobel(gray: np.ndarray, threshold: float, ksize: int) -> np.ndarray:
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ksize)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ksize)
    return _threshold_response(cv2.magnitude(dx, dy), threshold)


def _log(gray: np.ndarray, sigma: float, threshold: float) -> np.ndarray:
    # Float preprocessing preserves the weak changes sought by LoG.
    blurred = _smooth(gray.astype(np.float32), sigma)
    laplacian = cv2.Laplacian(blurred, cv2.CV_32F)

    # Include exact-zero pixels surrounded by responses of both signs.
    kernel = np.ones((3, 3), dtype=np.uint8)
    local_min = cv2.erode(laplacian, kernel)
    local_max = cv2.dilate(laplacian, kernel)
    exact_crossing = (laplacian == 0) & (local_min < 0) & (local_max > 0)
    response = np.where(exact_crossing, local_max - local_min, 0)

    # Assign a sign change between adjacent pixels to the pixel closest to zero.
    for first, second, target_first, target_second in (
        (laplacian[:, :-1], laplacian[:, 1:], response[:, :-1], response[:, 1:]),
        (laplacian[:-1, :], laplacian[1:, :], response[:-1, :], response[1:, :]),
        (laplacian[:-1, :-1], laplacian[1:, 1:], response[:-1, :-1], response[1:, 1:]),
        (laplacian[1:, :-1], laplacian[:-1, 1:], response[1:, :-1], response[:-1, 1:]),
    ):
        opposite_sign = ((first < 0) & (second > 0)) | ((first > 0) & (second < 0))
        strength = np.where(opposite_sign, np.abs(first - second), 0)
        nearest_first = np.abs(first) <= np.abs(second)
        np.maximum(target_first, np.where(nearest_first, strength, 0), out=target_first)
        np.maximum(target_second, np.where(nearest_first, 0, strength), out=target_second)

    return _threshold_response(response, threshold)


def detect(gray: np.ndarray, algorithm: str, params: dict) -> np.ndarray:
    """Detect edges in a uint8 grayscale image using the requested algorithm."""
    if gray.dtype != np.uint8 or gray.ndim != 2 or gray.size == 0:
        raise ValueError("Expected a nonempty two-dimensional uint8 grayscale image.")

    if algorithm == "sobel":
        return _sobel(gray, threshold=params["threshold"], ksize=params["ksize"])
    if algorithm == "log":
        return _log(gray, sigma=params["sigma"], threshold=params["threshold"])
    if algorithm == "canny":
        low = params["low"]
        high = params["high"]
        if not 0 <= low <= high <= 255:
            raise ValueError("Canny thresholds must satisfy 0 <= low <= high <= 255.")
        blurred = _smooth(gray, params["sigma"])
        return cv2.Canny(blurred, low, high, L2gradient=True) > 0

    raise ValueError(f"Unknown edge detection algorithm: {algorithm}")
