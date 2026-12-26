"""Select edge thresholds on BIPED validation and evaluate two test datasets."""

import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from experiments.run_baselines import score_row, write_csv
from src.dataset.loaders import Sample, discover_dataset, load_sample
from src.evaluation.boundary import BoundaryCounts, evaluate
from src.models.inference import load_model_bundles, predict_probabilities
from src.visualization.outputs import save_edge_image, save_image


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_metadata(model_dir: Path, bundles: dict[str, dict]) -> dict[str, dict]:
    metadata = {}
    for algorithm, bundle in bundles.items():
        path = (model_dir / f"{algorithm}.joblib").resolve()
        metadata[algorithm] = {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": file_sha256(path),
            "selected_parameters": bundle["selected_parameters"],
            "training_image_count": int(bundle["training_image_count"]),
            "training_samples": int(bundle["training_samples"]),
        }
    return metadata


def evaluate_split(
    samples: list[Sample],
    bundles: dict[str, dict],
    thresholds: dict[str, tuple[float, ...]],
    tolerance: float,
    batch_size: int,
    image_dir: Path,
    example_count: int,
    model_sizes: dict[str, int],
) -> tuple[list[dict], list[dict]]:
    if not samples:
        raise ValueError("The requested split contains no images.")

    dataset, split = samples[0].dataset, samples[0].split
    if any(sample.dataset != dataset or sample.split != split for sample in samples):
        raise ValueError("Each evaluation run must contain one dataset and split.")
    candidates = [
        (algorithm, threshold)
        for algorithm, values in thresholds.items()
        for threshold in values
    ]
    totals = {key: BoundaryCounts() for key in candidates}
    runtimes = {algorithm: 0.0 for algorithm in bundles}
    image_rows = []

    for index, sample in enumerate(samples):
        image, annotations = load_sample(sample)
        probabilities, elapsed = predict_probabilities(image, bundles, batch_size)
        save_examples = index < example_count
        image_name = f"{index + 1:03d}_{re.sub(r'[^a-zA-Z0-9_-]', '_', sample.image_id)}"
        if save_examples:
            save_image(image_dir / "input" / f"{image_name}.png", image)
            for annotation_index, annotation in enumerate(annotations, start=1):
                save_edge_image(
                    image_dir / "reference" / f"{image_name}_{annotation_index}.png",
                    annotation,
                )

        for algorithm, probability in probabilities.items():
            runtimes[algorithm] += elapsed[algorithm]
            if save_examples:
                save_image(
                    image_dir / algorithm / "probability" / f"{image_name}.png",
                    np.rint(probability * 255).astype(np.uint8),
                )
            for threshold in thresholds[algorithm]:
                prediction = probability >= threshold
                counts = evaluate(prediction, annotations, tolerance)
                totals[(algorithm, threshold)] += counts
                image_rows.append({
                    "dataset": dataset,
                    "split": split,
                    "image_id": sample.image_id,
                    "algorithm": algorithm,
                    "threshold": threshold,
                    "model_size_bytes": model_sizes[algorithm],
                    **score_row(counts, elapsed[algorithm], 1),
                })
                if save_examples:
                    save_edge_image(
                        image_dir / algorithm / f"threshold_{threshold}" / f"{image_name}.png",
                        prediction,
                    )

        if (index + 1) % 10 == 0 or index + 1 == len(samples):
            print(f"{dataset}/{split}: {index + 1}/{len(samples)} images", flush=True)

    summary = [
        {
            "dataset": dataset,
            "split": split,
            "algorithm": algorithm,
            "threshold": threshold,
            "model_size_bytes": model_sizes[algorithm],
            **score_row(totals[(algorithm, threshold)], runtimes[algorithm], len(samples)),
        }
        for algorithm, threshold in candidates
    ]
    return image_rows, summary


def select_thresholds(summary: list[dict], algorithms: tuple[str, ...]) -> dict[str, dict]:
    """Select each algorithm's first maximum-F1 threshold on validation."""
    return {
        algorithm: max(
            (row for row in summary if row["algorithm"] == algorithm),
            key=lambda row: row["f1"],
        )
        for algorithm in algorithms
    }


def write_json(path: Path, data: dict) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--biped-root", required=True, type=Path)
    parser.add_argument("--bsds-root", required=True, type=Path)
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "models.json",
    )
    parser.add_argument("--limit", type=int, help="Limit each evaluation split for a smoke run.")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    config = json.loads(args.config.read_text(encoding="utf-8"))
    candidates = tuple(float(value) for value in config["thresholds"])
    if (
        not candidates or len(set(candidates)) != len(candidates)
        or any(not np.isfinite(value) or not 0 <= value <= 1 for value in candidates)
    ):
        raise ValueError("Evaluation thresholds must be distinct finite values in [0, 1].")

    bundles = load_model_bundles(args.model_dir)
    reference = next(iter(bundles.values()))
    for field in ("seed", "validation_fraction"):
        if reference["training_config"].get(field) != config[field]:
            raise ValueError(f"Evaluation and training split configuration mismatch: {field}")

    biped = discover_dataset(
        "biped", args.biped_root, config["seed"], config["validation_fraction"],
    )
    bsds = discover_dataset(
        "bsds500", args.bsds_root, config["seed"], config["validation_fraction"],
    )
    training_count = sum(sample.split == "train" for sample in biped)
    checkpoint_training_count = int(reference["training_image_count"])
    if checkpoint_training_count > training_count:
        raise ValueError("Checkpoint training image count exceeds the BIPED training split.")
    if args.limit is None and checkpoint_training_count != training_count:
        raise ValueError("Full evaluation requires checkpoints trained on every BIPED training image.")

    validation = [sample for sample in biped if sample.split == "val"][:args.limit]
    biped_test = [sample for sample in biped if sample.split == "test"][:args.limit]
    bsds_test = [sample for sample in bsds if sample.split == "test"][:args.limit]
    if not validation or not biped_test or not bsds_test:
        raise ValueError("BIPED validation, BIPED test and BSDS500 test must contain images.")

    models = checkpoint_metadata(args.model_dir, bundles)
    model_sizes = {algorithm: model["size_bytes"] for algorithm, model in models.items()}
    run_id = f"biped_models_{datetime.now():%Y%m%d_%H%M%S_%f}"
    metrics_dir = PROJECT_ROOT / "results" / "metrics" / "model_evaluation" / run_id
    images_dir = PROJECT_ROOT / "results" / "images" / "model_evaluation" / run_id
    figures_dir = PROJECT_ROOT / "results" / "figures" / "model_evaluation" / run_id
    metrics_dir.mkdir(parents=True)
    write_json(metrics_dir / "run_config.json", {
        "run_id": run_id,
        "evaluation_type": "smoke" if args.limit is not None else "full",
        "image_limit": args.limit,
        "model_dir": str(args.model_dir.resolve()),
        "model_run_id": args.model_dir.resolve().name,
        "biped_root": str(args.biped_root.resolve()),
        "bsds_root": str(args.bsds_root.resolve()),
        "training_split_images": training_count,
        "checkpoint_training_images": checkpoint_training_count,
        "biped_validation_images": len(validation),
        "biped_test_images": len(biped_test),
        "bsds500_test_images": len(bsds_test),
        "models": models,
        "feature_names": list(reference["feature_names"]),
        "feature_groups": list(reference["feature_groups"]),
        "feature_config": reference["feature_config"],
        "training_config": reference["training_config"],
        "evaluation_config": config,
        "mean_time_definition": "Shared feature extraction plus each model's probability inference",
    })

    validation_rows, validation_summary = evaluate_split(
        validation, bundles, {algorithm: candidates for algorithm in bundles},
        config["boundary_tolerance"], config["prediction_batch_size"],
        images_dir / "biped" / "val", config["example_count"], model_sizes,
    )
    write_csv(metrics_dir / "validation_per_image.csv", validation_rows)
    write_csv(metrics_dir / "validation_thresholds.csv", validation_summary)
    selected = select_thresholds(validation_summary, tuple(bundles))
    frozen = {algorithm: (row["threshold"],) for algorithm, row in selected.items()}
    write_json(metrics_dir / "selected_thresholds.json", {
        "dataset": "biped",
        "split": "val",
        "selection_metric": "boundary_f1",
        "thresholds": {algorithm: values[0] for algorithm, values in frozen.items()},
        "validation_summary": selected,
    })

    test_rows = []
    test_summary = []
    for samples in (biped_test, bsds_test):
        dataset = samples[0].dataset
        rows, summary = evaluate_split(
            samples, bundles, frozen,
            config["boundary_tolerance"], config["prediction_batch_size"],
            images_dir / dataset / "test", config["example_count"], model_sizes,
        )
        test_rows.extend(rows)
        test_summary.extend(summary)
        for row in summary:
            print(
                f"{dataset} {row['algorithm']} threshold={row['threshold']:.2f} "
                f"P={row['precision']:.4f} R={row['recall']:.4f} "
                f"F1={row['f1']:.4f} time={row['mean_time_ms']:.2f} ms",
                flush=True,
            )

    write_csv(metrics_dir / "test_per_image.csv", test_rows)
    write_csv(metrics_dir / "test_summary.csv", test_summary)

    from src.visualization.model_outputs import save_evaluation_figures

    save_evaluation_figures(figures_dir, validation_summary, test_summary)
    print(f"Metrics: {metrics_dir}")
    print(f"Images:  {images_dir}")
    print(f"Figures: {figures_dir}")


if __name__ == "__main__":
    main()
