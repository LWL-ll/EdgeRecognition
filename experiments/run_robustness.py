"""Compare frozen Canny and random-forest edge detectors under image corruptions."""

import argparse
import csv
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from experiments.run_baselines import score_row, write_csv
from src.dataset.loaders import Sample, discover_dataset, load_sample
from src.detectors.traditional import detect
from src.evaluation.boundary import BoundaryCounts, evaluate
from src.evaluation.robustness import summarize_robustness
from src.models.inference import load_model_bundles, predict_probabilities
from src.postprocessing.edge_refinement import refine_edges
from src.preprocessing.corruptions import Condition, apply_corruption, build_conditions
from src.preprocessing.filters import preprocess
from src.visualization.outputs import save_edge_image, save_image
from src.visualization.robustness_outputs import (
    save_robustness_figures, save_robustness_preview,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ALGORITHMS = ("canny", "raw_rf", "optimized_rf")


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class CleanProbabilityScores:
    """Read and verify the lossless clean-image probability cache from v0.4.0."""

    def __init__(self, root: Path, model_sha256: str):
        self.root = root.resolve()
        self.manifest_path = self.root / "manifest.json"
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if manifest["model_metadata"]["sha256"] != model_sha256:
            raise ValueError("The clean probability cache belongs to another model.")
        self.model_sha256 = model_sha256
        self.entries = {}
        for entry in manifest["entries"].values():
            key = (entry["dataset"], entry["split"], entry["image_id"])
            if key in self.entries:
                raise ValueError(f"Duplicate cached image: {key}")
            self.entries[key] = entry
        if len(self.entries) != manifest["entry_count"]:
            raise ValueError("The clean probability cache manifest is incomplete.")

    def get(self, sample: Sample, image: np.ndarray) -> tuple[np.ndarray, float]:
        key = (sample.dataset, sample.split, sample.image_id)
        entry = self.entries[key]
        path = (self.root / entry["file"]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Invalid clean cache path for {sample.image_id}")
        with np.load(path, allow_pickle=False) as archive:
            probability = archive["probability"]
            metadata = json.loads(archive["metadata"].item())
        identity = {
            "dataset": sample.dataset,
            "split": sample.split,
            "image_id": sample.image_id,
            "image_path": str(sample.image_path.resolve()),
            "shape": list(image.shape[:2]),
            "image_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
            "model_sha256": self.model_sha256,
        }
        if any(entry.get(field) != value or metadata.get(field) != value
               for field, value in identity.items()):
            raise ValueError(f"Clean probability cache identity mismatch: {sample.image_id}")
        elapsed = float(metadata["inference_seconds"])
        if (
            probability.dtype != np.float32 or probability.shape != image.shape[:2]
            or not np.isfinite(probability).all()
            or np.any((probability < 0) | (probability > 1))
            or not np.isfinite(elapsed) or elapsed < 0
            or elapsed != entry["inference_seconds"]
        ):
            raise ValueError(f"Invalid cached probability or timing: {sample.image_id}")
        return probability, elapsed


def write_json_atomic(path: Path, data) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def write_csv_atomic(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    write_csv(temporary, rows)
    temporary.replace(path)


def run_detectors(
    image: np.ndarray,
    sample: Sample,
    condition: Condition,
    forest: dict[str, dict],
    clean_scores: CleanProbabilityScores,
    config: dict,
    post_config: dict,
) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, float], dict[str, float], np.ndarray]:
    canny_config = config["canny"][sample.dataset]
    start = perf_counter()
    gray = preprocess(image, canny_config["preprocessing"])
    canny = detect(gray, "canny", canny_config["params"])
    canny_seconds = perf_counter() - start

    if condition.family == "clean":
        probability, rf_seconds = clean_scores.get(sample, image)
    else:
        probabilities, timings = predict_probabilities(
            image, forest, config["prediction_batch_size"],
        )
        probability = probabilities["random_forest"]
        rf_seconds = timings["random_forest"]

    start = perf_counter()
    raw = probability >= config["raw_threshold"]
    raw_seconds = perf_counter() - start
    start = perf_counter()
    optimized = refine_edges(image, probability, post_config["selected_settings"], post_config)
    optimized_seconds = perf_counter() - start

    masks = {"canny": canny, "raw_rf": raw, "optimized_rf": optimized}
    detection_times = {
        "canny": canny_seconds,
        "raw_rf": rf_seconds + raw_seconds,
        "optimized_rf": rf_seconds + optimized_seconds,
    }
    rf_times = {"canny": 0.0, "raw_rf": rf_seconds, "optimized_rf": rf_seconds}
    post_times = {"canny": 0.0, "raw_rf": raw_seconds, "optimized_rf": optimized_seconds}
    return masks, detection_times, rf_times, post_times, probability


def metric_row(
    counts: BoundaryCounts,
    elapsed: float,
    rf_seconds: float,
    post_seconds: float,
    corruption_seconds: float,
    components: int,
    pixels: int,
    image_count: int,
) -> dict:
    return {
        **score_row(counts, elapsed, image_count),
        "mean_rf_ms": rf_seconds * 1000 / image_count,
        "mean_postprocess_ms": post_seconds * 1000 / image_count,
        "mean_corruption_ms": corruption_seconds * 1000 / image_count,
        "mean_component_count": components / image_count,
        "predicted_edge_fraction": counts.prediction_total / pixels,
        "total_pixels": pixels,
    }


def evaluate_condition(
    samples: list[Sample],
    condition: Condition,
    forest: dict[str, dict],
    clean_scores: CleanProbabilityScores,
    config: dict,
    post_config: dict,
    model_size: int,
    image_dir: Path | None,
) -> tuple[list[dict], list[dict]]:
    if not samples:
        raise ValueError("The selected test split is empty.")
    dataset = samples[0].dataset
    counts = {algorithm: BoundaryCounts() for algorithm in ALGORITHMS}
    times = {algorithm: 0.0 for algorithm in ALGORITHMS}
    rf_times = {algorithm: 0.0 for algorithm in ALGORITHMS}
    post_times = {algorithm: 0.0 for algorithm in ALGORITHMS}
    component_totals = {algorithm: 0 for algorithm in ALGORITHMS}
    distortion_total = 0.0
    pixels_total = 0
    per_image = []

    for index, sample in enumerate(samples):
        original, annotations = load_sample(sample)
        start = perf_counter()
        image = apply_corruption(original, condition, config["seed"], dataset, sample.image_id)
        corruption_seconds = perf_counter() - start
        distortion_total += corruption_seconds
        pixels_total += image.shape[0] * image.shape[1]
        masks, elapsed, rf_seconds, post_seconds, probability = run_detectors(
            image, sample, condition, forest, clean_scores, config, post_config,
        )

        for algorithm, mask in masks.items():
            if mask.dtype != np.bool_ or mask.shape != original.shape[:2]:
                raise ValueError(f"Invalid edge mask from {algorithm}: {sample.image_id}")
            matched = evaluate(mask, annotations, config["boundary_tolerance"])
            components = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[0] - 1
            counts[algorithm] += matched
            times[algorithm] += elapsed[algorithm]
            rf_times[algorithm] += rf_seconds[algorithm]
            post_times[algorithm] += post_seconds[algorithm]
            component_totals[algorithm] += components
            per_image.append({
                "dataset": dataset,
                "split": "test",
                "image_id": sample.image_id,
                "algorithm": algorithm,
                **condition.metadata(),
                "model_size_bytes": 0 if algorithm == "canny" else model_size,
                "rf_inference_cached": condition.family == "clean" and algorithm != "canny",
                **metric_row(
                    matched, elapsed[algorithm], rf_seconds[algorithm],
                    post_seconds[algorithm], corruption_seconds,
                    components, mask.size, 1,
                ),
            })

        if image_dir is not None and index < config["example_count"]:
            name = f"{index + 1:03d}_{re.sub(r'[^a-zA-Z0-9_-]', '_', sample.image_id)}.png"
            reference = np.logical_or.reduce(annotations)
            save_image(image_dir / "original" / name, original)
            save_image(image_dir / "distorted" / name, image)
            save_edge_image(image_dir / "reference" / name, reference)
            save_image(
                image_dir / "rf_probability" / name,
                np.rint(probability * 255).astype(np.uint8),
            )
            for algorithm, mask in masks.items():
                save_edge_image(image_dir / algorithm / name, mask)
            save_robustness_preview(
                image_dir / "comparison" / name, original, image,
                reference, masks, condition.label,
            )
        if (index + 1) % 20 == 0 or index + 1 == len(samples):
            print(
                f"{condition.identifier}/{dataset}: {index + 1}/{len(samples)} images",
                flush=True,
            )

    summary = [
        {
            "dataset": dataset,
            "split": "test",
            "algorithm": algorithm,
            **condition.metadata(),
            "model_size_bytes": 0 if algorithm == "canny" else model_size,
            "rf_inference_cached": condition.family == "clean" and algorithm != "canny",
            **metric_row(
                counts[algorithm], times[algorithm], rf_times[algorithm],
                post_times[algorithm], distortion_total, component_totals[algorithm],
                pixels_total, len(samples),
            ),
        }
        for algorithm in ALGORITHMS
    ]
    return per_image, summary


def load_completed(
    per_image_path: Path,
    summary_path: Path,
    samples: list[Sample],
    condition: Condition,
) -> tuple[list[dict], list[dict]] | None:
    """Validate a completed dataset-condition pair before reusing its records."""
    if not per_image_path.exists() or not summary_path.exists():
        return None
    with per_image_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    dataset = samples[0].dataset
    expected_ids = {sample.image_id for sample in samples}
    if (
        len(rows) != len(samples) * len(ALGORITHMS) or len(summary) != len(ALGORITHMS)
        or {row["algorithm"] for row in summary} != set(ALGORITHMS)
        or any(row["dataset"] != dataset or row["condition_id"] != condition.identifier
               for row in rows + summary)
        or any(row["image_count"] != len(samples) for row in summary)
    ):
        raise ValueError(f"Unexpected completed experiment records: {condition.identifier}/{dataset}")
    for algorithm in ALGORITHMS:
        image_rows = [row for row in rows if row["algorithm"] == algorithm]
        if len(image_rows) != len(samples) or {row["image_id"] for row in image_rows} != expected_ids:
            raise ValueError(f"Incomplete image records: {condition.identifier}/{dataset}/{algorithm}")
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--clean-cache", required=True, type=Path)
    parser.add_argument("--biped-root", required=True, type=Path)
    parser.add_argument("--bsds-root", required=True, type=Path)
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "robustness.json",
    )
    parser.add_argument(
        "--postprocessing-config", type=Path,
        default=PROJECT_ROOT / "configs" / "postprocessing.json",
    )
    parser.add_argument("--limit", type=int, help="Limit each test split for a smoke run.")
    parser.add_argument("--resume-run", help="Continue a previous run by its run ID.")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    config = json.loads(args.config.read_text(encoding="utf-8"))
    post_config = json.loads(args.postprocessing_config.read_text(encoding="utf-8"))
    if config["raw_threshold"] != post_config["raw_threshold"]:
        raise ValueError("Robustness and postprocessing raw RF thresholds must agree.")
    conditions = build_conditions(config)
    biped = discover_dataset(
        "biped", args.biped_root, config["seed"], config["validation_fraction"],
    )
    bsds = discover_dataset(
        "bsds500", args.bsds_root, config["seed"], config["validation_fraction"],
    )
    test_sets = {
        "biped": [sample for sample in biped if sample.split == "test"][:args.limit],
        "bsds500": [sample for sample in bsds if sample.split == "test"][:args.limit],
    }
    if any(not samples for samples in test_sets.values()):
        raise ValueError("Both test datasets must contain images.")

    bundle = load_model_bundles(args.model_dir)["random_forest"]
    if bundle["training_image_count"] != sum(sample.split == "train" for sample in biped):
        raise ValueError("The full BIPED-trained random forest is required.")
    for field in ("seed", "validation_fraction"):
        if bundle["training_config"][field] != config[field]:
            raise ValueError(f"Checkpoint and robustness split configuration mismatch: {field}")
    forest = {"random_forest": bundle}
    model_file = (args.model_dir / "random_forest.joblib").resolve()
    model_sha = file_sha256(model_file)
    model_size = model_file.stat().st_size
    clean_scores = CleanProbabilityScores(args.clean_cache, model_sha)

    if args.resume_run is not None:
        if not re.fullmatch(r"robustness_\d{8}_\d{6}_\d{6}", args.resume_run):
            parser.error("Invalid resume run ID")
        run_id = args.resume_run
    else:
        run_id = f"robustness_{datetime.now():%Y%m%d_%H%M%S_%f}"
    metrics_dir = PROJECT_ROOT / "results" / "metrics" / "robustness" / run_id
    images_dir = PROJECT_ROOT / "results" / "images" / "robustness" / run_id
    figures_dir = PROJECT_ROOT / "results" / "figures" / "robustness" / run_id
    run_metadata = {
        "run_id": run_id,
        "image_limit": args.limit,
        "model_file": str(model_file),
        "model_sha256": model_sha,
        "model_size_bytes": model_size,
        "model_training_images": bundle["training_image_count"],
        "model_training_samples": bundle["training_samples"],
        "clean_cache": str(args.clean_cache.resolve()),
        "clean_cache_manifest_sha256": file_sha256(clean_scores.manifest_path),
        "dataset_roots": {
            "biped": str(args.biped_root.resolve()),
            "bsds500": str(args.bsds_root.resolve()),
        },
        "test_images": {dataset: len(samples) for dataset, samples in test_sets.items()},
        "image_ids": {dataset: [sample.image_id for sample in samples]
                      for dataset, samples in test_sets.items()},
        "conditions": [condition.metadata() for condition in conditions],
        "config": config,
        "postprocessing_config": post_config,
        "time_definition": "Detection time includes Canny preprocessing/detection or RF feature extraction/prediction and threshold/refinement. Clean RF inference time uses the original cache measurement. Corruption time is recorded separately.",
    }
    config_path = metrics_dir / "run_config.json"
    if args.resume_run is not None:
        if json.loads(config_path.read_text(encoding="utf-8")) != run_metadata:
            raise ValueError("Resume configuration differs from the original run.")
    else:
        metrics_dir.mkdir(parents=True)
        write_json_atomic(config_path, run_metadata)

    all_images, all_summary, completed = [], [], []
    total_jobs = len(conditions) * len(test_sets)
    for condition in conditions:
        condition_dir = metrics_dir / "conditions" / condition.identifier
        condition_dir.mkdir(parents=True, exist_ok=True)
        for dataset, samples in test_sets.items():
            per_image_path = condition_dir / f"{dataset}_per_image.csv"
            summary_path = condition_dir / f"{dataset}_summary.json"
            previous = load_completed(per_image_path, summary_path, samples, condition)
            if previous is None:
                print(f"Starting {condition.identifier}/{dataset}", flush=True)
                rows, summary = evaluate_condition(
                    samples, condition, forest, clean_scores, config, post_config, model_size,
                    images_dir / condition.identifier / dataset,
                )
                write_csv_atomic(per_image_path, rows)
                write_json_atomic(summary_path, summary)
            else:
                print(f"Reusing completed {condition.identifier}/{dataset}", flush=True)
                rows, summary = previous
            all_images.extend(rows)
            all_summary.extend(summary)
            completed.append({"condition_id": condition.identifier, "dataset": dataset})
            write_json_atomic(metrics_dir / "progress.json", {
                "completed_jobs": completed,
                "completed_count": len(completed),
                "total_jobs": total_jobs,
            })
            scores = ", ".join(f"{row['algorithm']} F1={row['f1']:.4f}" for row in summary)
            print(f"Completed {len(completed)}/{total_jobs}: {condition.identifier}/{dataset}: {scores}", flush=True)

    conditions_summary, family_summary, overall_summary = summarize_robustness(all_summary)
    write_csv_atomic(metrics_dir / "per_image.csv", all_images)
    write_csv_atomic(metrics_dir / "condition_summary.csv", conditions_summary)
    write_csv_atomic(metrics_dir / "family_summary.csv", family_summary)
    write_csv_atomic(metrics_dir / "overall_summary.csv", overall_summary)
    write_csv_atomic(metrics_dir / "clean_comparison.csv", [
        row for row in conditions_summary if row["family"] == "clean"
    ])
    save_robustness_figures(figures_dir, conditions_summary, family_summary, overall_summary)
    write_json_atomic(metrics_dir / "summary.json", {
        "run_id": run_id,
        "completed_conditions": len(conditions),
        "image_evaluations": len(all_images),
        "test_images": run_metadata["test_images"],
        "overall": overall_summary,
    })
    for row in overall_summary:
        print(
            f"{row['dataset']} {row['algorithm']}: mean corrupted F1={row['mean_f1']:.4f}",
            flush=True,
        )
    print(f"Metrics: {metrics_dir}", flush=True)
    print(f"Images:  {images_dir}", flush=True)
    print(f"Figures: {figures_dir}", flush=True)


if __name__ == "__main__":
    main()
