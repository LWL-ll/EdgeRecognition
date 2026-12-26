"""Lossless, model-bound cache of original random-forest probability maps."""

import json
import math
import re
from hashlib import sha256
from pathlib import Path

import numpy as np

from src.dataset.loaders import Sample
from src.models.inference import load_model_bundles, predict_probabilities


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_probability(probability: np.ndarray, shape: tuple[int, int]) -> None:
    if (
        probability.shape != shape or probability.dtype != np.float32
        or not np.isfinite(probability).all()
        or np.any((probability < 0) | (probability > 1))
    ):
        raise ValueError("Invalid cached probability map: expected finite float32 values in [0, 1].")


class ProbabilityCache:
    """Reuse exact full-resolution random-forest scores across experiment stages."""

    def __init__(self, root: Path, model_dir: Path, batch_size: int):
        if (
            isinstance(batch_size, (bool, np.bool_))
            or not isinstance(batch_size, (int, np.integer)) or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer.")
        self.root = Path(root).resolve()
        self.batch_size = int(batch_size)
        model_file = (Path(model_dir) / "random_forest.joblib").resolve()
        bundle = load_model_bundles(model_dir)["random_forest"]
        if bundle["training_image_count"] != 160 or bundle["dataset"] != "biped":
            raise ValueError("The cache requires a random forest trained on all 160 BIPED training images.")
        self._bundles = {"random_forest": bundle}
        self.model_metadata = {
            "algorithm": "random_forest",
            "dataset": bundle["dataset"],
            "path": str(model_file),
            "size_bytes": model_file.stat().st_size,
            "sha256": _file_sha256(model_file),
            "training_image_count": int(bundle["training_image_count"]),
            "training_samples": int(bundle["training_samples"]),
            "training_config": bundle["training_config"],
            "feature_config": bundle["feature_config"],
            "feature_names": list(bundle["feature_names"]),
            "feature_groups": list(bundle["feature_groups"]),
            "selected_parameters": bundle["selected_parameters"],
        }
        self.model_metadata = json.loads(json.dumps(self.model_metadata))

        self.root.mkdir(parents=True, exist_ok=True)
        manifest_path = self.root / "manifest.json"
        self._entries = {}
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                manifest.get("model_metadata") != self.model_metadata
                or manifest.get("batch_size") != self.batch_size
                or not isinstance(manifest.get("entries"), dict)
            ):
                raise ValueError("The existing probability cache belongs to another model or inference configuration.")
            self._entries = manifest["entries"]
        else:
            self.finish()

    def finish(self) -> None:
        """Persist the cache manifest, including the original inference timings."""
        manifest = {
            "model_metadata": self.model_metadata,
            "batch_size": self.batch_size,
            "entry_count": len(self._entries),
            "entries": self._entries,
        }
        temporary = self.root / "manifest.json.tmp"
        temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.root / "manifest.json")

    def get(self, sample: Sample, image_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        if sample.dataset not in {"biped", "bsds500"} or sample.split not in {"train", "val", "test"}:
            raise ValueError("Invalid dataset or split for the probability cache.")
        if not sample.image_id or not isinstance(sample.image_id, str):
            raise ValueError("An image identifier is required for the probability cache.")
        if (
            image_bgr.dtype != np.uint8 or image_bgr.ndim != 3
            or image_bgr.shape[2] != 3 or not image_bgr.size
        ):
            raise ValueError("Expected a nonempty uint8 BGR image.")

        identity_hash = sha256(sample.image_id.encode("utf-8")).hexdigest()[:16]
        safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", sample.image_id)[:80]
        path = self.root / sample.dataset / sample.split / f"{safe_name}_{identity_hash}.npz"
        key = path.relative_to(self.root).as_posix()
        identity = {
            "dataset": sample.dataset,
            "split": sample.split,
            "image_id": sample.image_id,
            "image_path": str(sample.image_path.resolve()),
            "shape": list(image_bgr.shape[:2]),
            "image_sha256": sha256(image_bgr.tobytes()).hexdigest(),
            "model_sha256": self.model_metadata["sha256"],
            "batch_size": self.batch_size,
        }

        if path.exists():
            with np.load(path, allow_pickle=False) as archive:
                probability = archive["probability"]
                metadata = json.loads(archive["metadata"].item())
            if any(metadata.get(name) != value for name, value in identity.items()):
                raise ValueError(f"Probability cache metadata mismatch for {sample.image_id}.")
            elapsed = metadata.get("inference_seconds")
            if not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError(f"Invalid cached inference time for {sample.image_id}.")
            _validate_probability(probability, image_bgr.shape[:2])
        else:
            probabilities, timings = predict_probabilities(image_bgr, self._bundles, self.batch_size)
            probability = probabilities["random_forest"]
            elapsed = float(timings["random_forest"])
            _validate_probability(probability, image_bgr.shape[:2])
            if not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError(f"Invalid model inference time for {sample.image_id}.")
            metadata = {**identity, "inference_seconds": elapsed}
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".npz.tmp")
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, probability=probability, metadata=json.dumps(metadata))
            temporary.replace(path)

        entry = {**metadata, "file": key}
        if self._entries.get(key) != entry:
            self._entries[key] = entry
            self.finish()
        return probability, float(elapsed)
