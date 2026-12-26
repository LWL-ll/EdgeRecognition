"""Image preprocessing for grayscale edge detection."""

import cv2
import numpy as np


def preprocess(image_bgr: np.ndarray, method: str) -> np.ndarray:
    """Convert a BGR image to grayscale and apply the selected method."""
    if image_bgr.dtype != np.uint8 or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Expected a three-channel uint8 BGR image.")

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    if method == "none":
        return gray
    if method == "gaussian":
        return cv2.GaussianBlur(gray, (5, 5), 1.0)
    if method == "median":
        return cv2.medianBlur(gray, 5)
    if method == "clahe":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    raise ValueError(f"Unknown preprocessing method: {method}")
