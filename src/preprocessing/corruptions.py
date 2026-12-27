"""Reproducible photometric and blur disturbances for robustness experiments."""

from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from numbers import Real

import cv2
import numpy as np


@dataclass(frozen=True)
class Condition:
    identifier: str
    family: str
    parameter_name: str
    value: float
    label: str

    def metadata(self) -> dict:
        return {
            "condition_id": self.identifier,
            "family": self.family,
            "parameter_name": self.parameter_name,
            "parameter_value": self.value,
            "condition_label": self.label,
        }


def _validated_value(family: str, value: Real) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"Expected a finite numeric parameter for {family}.")
    value = float(value)
    if family == "clean":
        if value != 0:
            raise ValueError("The clean condition requires a zero parameter.")
    elif family in ("noise", "contrast", "blur"):
        if value < 0:
            raise ValueError(f"The {family} parameter must be nonnegative.")
    elif family != "lighting":
        raise ValueError(f"Unknown corruption family: {family}")
    return value


def build_conditions(config: dict) -> list[Condition]:
    """Build the clean reference and configured interference levels in fixed order."""
    families = {
        "noise": ("sigma", "Gaussian noise"),
        "lighting": ("offset", "Brightness"),
        "contrast": ("factor", "Contrast"),
        "blur": ("sigma", "Gaussian blur"),
    }
    levels = config.get("conditions")
    if not isinstance(levels, dict) or set(levels) != set(families):
        raise ValueError("Expected condition lists for noise, lighting, contrast and blur.")

    conditions = [Condition("clean", "clean", "none", 0.0, "Clean")]
    identifiers = {"clean"}
    for family, (parameter_name, family_label) in families.items():
        if not isinstance(levels[family], (list, tuple)) or not levels[family]:
            raise ValueError(f"Expected a nonempty list of {family} parameters.")
        for raw_value in levels[family]:
            value = _validated_value(family, raw_value)
            formatted = str(value if value != 0 else 0.0)
            if formatted.endswith(".0"):
                formatted = formatted[:-2]
            slug = formatted.replace("-", "m").replace("+", "p").replace(".", "p")
            identifier = f"{family}_{parameter_name}_{slug}"
            if identifier in identifiers:
                raise ValueError(f"Duplicate condition identifier: {identifier}")
            identifiers.add(identifier)
            conditions.append(Condition(identifier, family, parameter_name, value, f"{family_label} {formatted}"))
    return conditions


def _uint8_image(pixels: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(pixels), 0, 255).astype(np.uint8)


def apply_corruption(
    image_bgr: np.ndarray,
    condition: Condition,
    seed: int,
    dataset: str,
    image_id: str,
) -> np.ndarray:
    """Apply a deterministic corruption without modifying the original BGR image."""
    if (
        not isinstance(image_bgr, np.ndarray)
        or image_bgr.dtype != np.uint8
        or image_bgr.ndim != 3
        or image_bgr.shape[2] != 3
        or image_bgr.shape[0] == 0
        or image_bgr.shape[1] == 0
    ):
        raise ValueError("Expected a nonempty three-channel uint8 BGR image.")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError("Seed must be an integer.")
    if not isinstance(dataset, str) or not dataset or not isinstance(image_id, str) or not image_id:
        raise ValueError("Dataset and image identifier must be nonempty strings.")

    family = condition.family
    value = _validated_value(family, condition.value)
    identity_value = 1.0 if family == "contrast" else 0.0
    if value == identity_value:
        return image_bgr.copy()

    if family == "blur":
        return cv2.GaussianBlur(image_bgr, (0, 0), sigmaX=value, sigmaY=value, borderType=cv2.BORDER_REFLECT_101)

    pixels = image_bgr.astype(np.float32)
    if family == "noise":
        # The seed is image-specific and independent of the noise severity, so
        # the same Gaussian field is scaled consistently across all noise levels.
        key = json.dumps([int(seed), dataset, image_id], ensure_ascii=False).encode("utf-8")
        image_seed = int.from_bytes(sha256(key).digest()[:16], "big")
        generator = np.random.default_rng(image_seed)
        noise = generator.standard_normal(image_bgr.shape, dtype=np.float32)
        return _uint8_image(pixels + noise * value)
    if family == "lighting":
        return _uint8_image(pixels + value)
    if family == "contrast":
        center = pixels.mean(axis=(0, 1), keepdims=True)
        return _uint8_image(center + value * (pixels - center))

    raise ValueError(f"Unknown corruption family: {family}")
