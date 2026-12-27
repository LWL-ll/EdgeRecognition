"""Integrated, full-resolution static image edge recognition."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from src.detectors.traditional import detect
from src.models.inference import load_model_bundles, predict_probabilities
from src.postprocessing.edge_refinement import refine_edges
from src.preprocessing.filters import preprocess


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "system.json"


@dataclass(frozen=True)
class RecognitionResult:
    masks: dict[str, np.ndarray]
    probability: np.ndarray
    elapsed_ms: dict[str, float]
    canny_profile: str
    rf_inference_ms: float
    refinement_ms: float


def _validate_image(image_bgr: np.ndarray) -> None:
    if (
        not isinstance(image_bgr, np.ndarray)
        or image_bgr.dtype != np.uint8
        or image_bgr.ndim != 3
        or image_bgr.shape[2] != 3
        or image_bgr.size == 0
    ):
        raise ValueError("Expected a nonempty, three-channel uint8 BGR image.")


def decode_image(data: bytes) -> np.ndarray:
    """Decode uploaded image bytes without requiring a filesystem copy."""
    if not data:
        raise ValueError("The image file is empty.")
    try:
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as error:
        raise ValueError("The provided data could not be decoded as an image.") from error
    if image is None:
        raise ValueError("The provided data could not be decoded as an image.")
    _validate_image(image)
    return image


def binary_raster(mask: np.ndarray) -> np.ndarray:
    """Convert an edge mask to black lines on a white uint8 background."""
    if mask.dtype != np.bool_ or mask.ndim != 2 or not mask.size:
        raise ValueError("Expected a nonempty two-dimensional boolean edge mask.")
    return np.where(mask, 0, 255).astype(np.uint8)


def encode_edge_png(mask: np.ndarray) -> bytes:
    success, encoded = cv2.imencode(".png", binary_raster(mask))
    if not success:
        raise ValueError("The edge mask could not be encoded as PNG.")
    return encoded.tobytes()


def _project_path(value: str) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


class EdgeRecognitionSystem:
    """Load the selected model once and compare three frozen edge detectors."""

    def __init__(self, config_path: Path = DEFAULT_CONFIG):
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        model_dir = _project_path(config["model_dir"])
        post_config = json.loads(
            _project_path(config["postprocessing_config"]).read_text(encoding="utf-8")
        )
        robustness_config = json.loads(
            _project_path(config["robustness_config"]).read_text(encoding="utf-8")
        )
        bundle = load_model_bundles(model_dir)["random_forest"]
        if bundle["training_image_count"] != 160 or bundle["dataset"] != "biped":
            raise ValueError("The system requires the full BIPED-trained random forest.")

        self._forest = {"random_forest": bundle}
        self._post_config = post_config
        self._raw_threshold = float(post_config["raw_threshold"])
        self.postprocessing_settings = dict(post_config["selected_settings"])
        self._canny_profiles = robustness_config["canny"]
        self.profiles = tuple(self._canny_profiles)
        self.default_canny_profile = config["default_canny_profile"]
        if self.default_canny_profile not in self.profiles:
            raise ValueError("The default Canny profile is unavailable.")
        self._batch_size = config["prediction_batch_size"]
        if (
            isinstance(self._batch_size, bool)
            or not isinstance(self._batch_size, int)
            or self._batch_size <= 0
        ):
            raise ValueError("prediction_batch_size must be a positive integer.")

        model_file = model_dir / "random_forest.joblib"
        with model_file.open("rb") as stream:
            model_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        self.model_metadata = {
            "algorithm": "random_forest",
            "path": str(model_file),
            "sha256": model_sha,
            "size_bytes": model_file.stat().st_size,
            "training_images": int(bundle["training_image_count"]),
            "training_samples": int(bundle["training_samples"]),
            "feature_names": list(bundle["feature_names"]),
            "selected_parameters": bundle["selected_parameters"],
            "raw_threshold": self._raw_threshold,
        }

    def recognize(
        self, image_bgr: np.ndarray, canny_profile: str | None = None,
    ) -> RecognitionResult:
        """Generate Canny, raw RF and refined RF edges from one input image."""
        _validate_image(image_bgr)
        profile = self.default_canny_profile if canny_profile is None else canny_profile
        if profile not in self._canny_profiles:
            raise ValueError(f"Unknown Canny profile: {profile}")
        canny_config = self._canny_profiles[profile]

        start = perf_counter()
        gray = preprocess(image_bgr, canny_config["preprocessing"])
        canny = detect(gray, "canny", canny_config["params"])
        canny_seconds = perf_counter() - start

        probabilities, timings = predict_probabilities(
            image_bgr, self._forest, self._batch_size,
        )
        probability = probabilities["random_forest"]
        rf_seconds = timings["random_forest"]

        start = perf_counter()
        raw = probability >= self._raw_threshold
        raw_seconds = perf_counter() - start

        start = perf_counter()
        optimized = refine_edges(
            image_bgr, probability, self.postprocessing_settings, self._post_config,
        )
        refinement_seconds = perf_counter() - start

        return RecognitionResult(
            masks={"canny": canny, "raw_rf": raw, "optimized_rf": optimized},
            probability=probability,
            elapsed_ms={
                "canny": canny_seconds * 1000,
                "raw_rf": (rf_seconds + raw_seconds) * 1000,
                "optimized_rf": (rf_seconds + refinement_seconds) * 1000,
            },
            canny_profile=profile,
            rf_inference_ms=rf_seconds * 1000,
            refinement_ms=refinement_seconds * 1000,
        )
