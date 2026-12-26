"""Directional non-maximum suppression of edge probability maps."""

import cv2
import numpy as np


def _lab_tensor_angle(image_bgr: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    # Floating-point Lab preserves weak chromatic gradients. Normalize each
    # channel to an approximately comparable range before combining them.
    lab = cv2.cvtColor(image_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    lab /= np.array([100.0, 255.0, 255.0], dtype=np.float32)
    lab = cv2.GaussianBlur(lab, (0, 0), sigmaX=sigma, sigmaY=sigma)
    dx = cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    dy = cv2.Sobel(lab, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    jxx = cv2.GaussianBlur(np.sum(dx * dx, axis=2), (0, 0), sigmaX=sigma)
    jyy = cv2.GaussianBlur(np.sum(dy * dy, axis=2), (0, 0), sigmaX=sigma)
    jxy = cv2.GaussianBlur(np.sum(dx * dy, axis=2), (0, 0), sigmaX=sigma)
    angle = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    return angle, jxx + jyy


def _ridge_angle(probability: np.ndarray, sigma: float) -> np.ndarray:
    smooth = cv2.GaussianBlur(probability, (0, 0), sigmaX=sigma, sigmaY=sigma)
    dxx = cv2.Sobel(smooth, cv2.CV_32F, 2, 0, ksize=3, scale=0.25)
    dyy = cv2.Sobel(smooth, cv2.CV_32F, 0, 2, ksize=3, scale=0.25)
    dxy = cv2.Sobel(smooth, cv2.CV_32F, 1, 1, ksize=3, scale=0.25)
    # The lower Hessian eigenvalue corresponds to curvature across a ridge.
    return 0.5 * np.arctan2(2.0 * dxy, dxx - dyy) + np.float32(np.pi / 2)


def non_maximum_suppression(
    image_bgr: np.ndarray,
    probability: np.ndarray,
    method: str,
    sigma: float = 1.0,
    step: float = 1.0,
) -> np.ndarray:
    """Retain directional probability maxima, resolving equal peaks consistently."""
    if (
        image_bgr.dtype != np.uint8
        or image_bgr.ndim != 3
        or image_bgr.shape[2] != 3
        or not image_bgr.size
    ):
        raise ValueError("Expected a nonempty uint8 BGR image.")
    probability = np.asarray(probability, dtype=np.float32)
    if (
        probability.shape != image_bgr.shape[:2]
        or not np.isfinite(probability).all()
        or np.any((probability < 0) | (probability > 1))
    ):
        raise ValueError("Probability must be a finite [0, 1] map matching the image.")
    if not np.isfinite(sigma) or sigma <= 0 or not np.isfinite(step) or step <= 0:
        raise ValueError("NMS sigma and sampling step must be positive and finite.")

    if method == "lab_tensor":
        angle, energy = _lab_tensor_angle(image_bgr, sigma)
        # In locally constant image regions the tensor has no reliable direction.
        # Use the probability ridge itself for those pixels.
        flat = energy <= np.finfo(np.float32).eps ** 2
        if flat.any():
            angle = np.where(flat, _ridge_angle(probability, sigma), angle)
    elif method == "probability_ridge":
        angle = _ridge_angle(probability, sigma)
    else:
        raise ValueError(f"Unknown NMS method: {method}")

    normal_x = np.cos(angle)
    normal_y = np.sin(angle)
    # A normal is unoriented. Give it a canonical sign so a tie across two
    # adjacent pixels always keeps the same side of the plateau.
    vertical = np.abs(normal_x) < 1e-6
    flip = np.where(vertical, normal_y < 0, normal_x < 0)
    normal_x = np.where(flip, -normal_x, normal_x)
    normal_y = np.where(flip, -normal_y, normal_y)
    rows, columns = np.indices(probability.shape, dtype=np.float32)
    x_offset = np.float32(step) * normal_x
    y_offset = np.float32(step) * normal_y
    forward = cv2.remap(
        probability, columns + x_offset, rows + y_offset, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    backward = cv2.remap(
        probability, columns - x_offset, rows - y_offset, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    # Interpolation can introduce float32 rounding errors on a constant map.
    # A strict comparison on one side removes flat responses and equal bands.
    epsilon = np.float32(4 * np.finfo(np.float32).eps)
    keep = (probability >= forward - epsilon) & (probability > backward + epsilon)
    return np.where(keep, probability, np.float32(0.0))
