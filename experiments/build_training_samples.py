"""Build reproducible pixel-level training samples from the training split."""

import argparse
import csv
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from src.dataset.loaders import discover_dataset, load_sample
from src.dataset.sampling import SAMPLE_TYPE_NAMES, sample_pixels
from src.features.extractor import extract_features, gradient_magnitude
from src.visualization.feature_outputs import save_feature_preview, save_sample_analysis


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def sample_type_counts(types: np.ndarray) -> dict[str, int]:
    return {
        name: int(np.count_nonzero(types == code))
        for code, name in SAMPLE_TYPE_NAMES.items()
    }


def feature_statistics(
    features: np.ndarray,
    labels: np.ndarray,
    types: np.ndarray,
    names: tuple[str, ...],
    groups: tuple[str, ...],
) -> list[dict]:
    masks = {
        "positive": labels == 1,
        "negative": labels == 0,
        "ordinary_negative": types == 1,
        "hard_negative": types == 2,
    }
    distributions = {}
    for name, mask in masks.items():
        if mask.any():
            subset = features[mask]
            distributions[name] = (
                subset.mean(axis=0, dtype=np.float64),
                subset.std(axis=0, dtype=np.float64),
            )
        else:
            distributions[name] = (None, None)

    rows = []
    for index, (name, group) in enumerate(zip(names, groups, strict=True)):
        row = {"feature": name, "group": group}
        for label, (means, deviations) in distributions.items():
            row[f"{label}_mean"] = float(means[index]) if means is not None else None
            row[f"{label}_std"] = float(deviations[index]) if deviations is not None else None
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("biped", "bsds500"))
    parser.add_argument("--root", required=True, type=Path, help="Dataset directory")
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "features.json",
    )
    parser.add_argument("--limit", type=int, help="Small training-split smoke run")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    config = json.loads(args.config.read_text(encoding="utf-8"))
    samples = discover_dataset(
        args.dataset, args.root, config["seed"], config["validation_fraction"],
    )
    training = [sample for sample in samples if sample.split == "train"]
    selected = training[:args.limit]
    if not selected:
        raise ValueError("The training split is empty.")

    run_id = f"{args.dataset}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    sample_dir = PROJECT_ROOT / "datasets" / "samples" / run_id
    metrics_dir = PROJECT_ROOT / "results" / "metrics" / "feature_samples" / run_id
    figures_dir = PROJECT_ROOT / "results" / "figures" / "feature_samples" / run_id
    sample_dir.mkdir(parents=True)
    metrics_dir.mkdir(parents=True)
    figures_dir.mkdir(parents=True)

    feature_batches = []
    label_batches = []
    type_batches = []
    coordinate_batches = []
    image_index_batches = []
    image_rows = []
    feature_names = None
    feature_groups = None
    preview_count = 0

    for index, sample in enumerate(selected):
        image, annotations = load_sample(sample)
        reference = np.logical_or.reduce(annotations)
        gradient = gradient_magnitude(image)
        rng = np.random.default_rng(np.random.SeedSequence([config["seed"], index]))
        pixels = sample_pixels(annotations, gradient, rng, config["sampling"])
        coordinates = pixels.coordinates
        counts = sample_type_counts(pixels.sample_types)
        image_rows.append({
            "dataset": args.dataset,
            "split": sample.split,
            "image_index": index,
            "image_id": sample.image_id,
            "height": image.shape[0],
            "width": image.shape[1],
            "annotation_count": len(annotations),
            "positive_available": pixels.positive_available,
            "ordinary_negative_available": pixels.ordinary_negative_available,
            "hard_negative_available": pixels.hard_negative_available,
            "hard_threshold": pixels.hard_threshold,
            **counts,
            "total_samples": len(pixels.labels),
        })

        if len(coordinates):
            if preview_count < config["preview_count"]:
                dense = extract_features(image, config["features"])
                values = dense.values[coordinates[:, 0], coordinates[:, 1]]
                image_name = re.sub(r"[^a-zA-Z0-9_-]", "_", sample.image_id)
                save_feature_preview(
                    figures_dir / f"{preview_count + 1:02d}_{image_name}_features.png",
                    image, reference, dense, coordinates, pixels.sample_types,
                )
                names, groups = dense.names, dense.groups
                preview_count += 1
                del dense
            else:
                features = extract_features(image, config["features"], coordinates)
                values, names, groups = features.values, features.names, features.groups

            if feature_names is None:
                feature_names, feature_groups = names, groups
            if names != feature_names or groups != feature_groups:
                raise ValueError(f"Feature schema changed for {sample.image_id}")
            if values.shape != (len(coordinates), len(feature_names)):
                raise ValueError(f"Feature shape mismatch for {sample.image_id}")
            if values.dtype != np.float32 or not np.isfinite(values).all():
                raise ValueError(f"Invalid feature values for {sample.image_id}")
            if not np.array_equal(
                reference[coordinates[:, 0], coordinates[:, 1]],
                pixels.labels.astype(bool),
            ):
                raise ValueError(f"Sample/annotation disagreement for {sample.image_id}")

            feature_batches.append(values)
            label_batches.append(pixels.labels)
            type_batches.append(pixels.sample_types)
            coordinate_batches.append(coordinates)
            image_index_batches.append(np.full(len(coordinates), index, dtype=np.int32))

        if (index + 1) % 10 == 0 or index + 1 == len(selected):
            print(f"train: {index + 1}/{len(selected)} images", flush=True)

    if not feature_batches:
        raise ValueError("No training pixels were sampled.")

    X = np.concatenate(feature_batches, axis=0)
    y = np.concatenate(label_batches)
    types = np.concatenate(type_batches)
    coordinates = np.concatenate(coordinate_batches, axis=0)
    image_index = np.concatenate(image_index_batches)
    del feature_batches, label_batches, type_batches, coordinate_batches, image_index_batches

    counts = sample_type_counts(types)
    positive_count = counts["positive"]
    negative_count = counts["ordinary_negative"] + counts["hard_negative"]
    if positive_count == 0 or negative_count == 0:
        raise ValueError("Training samples must contain both positive and negative pixels.")

    samples_file = sample_dir / "training_samples.npz"
    np.savez_compressed(
        samples_file,
        X=X,
        y=y,
        sample_types=types,
        coordinates=coordinates,
        image_index=image_index,
        image_ids=np.asarray([sample.image_id for sample in selected], dtype=str),
        feature_names=np.asarray(feature_names, dtype=str),
        feature_groups=np.asarray(feature_groups, dtype=str),
        dataset=np.asarray(args.dataset),
        split=np.asarray("train"),
        config_json=np.asarray(json.dumps(config, ensure_ascii=False, sort_keys=True)),
    )

    statistics = feature_statistics(X, y, types, feature_names, feature_groups)
    write_csv(metrics_dir / "per_image_samples.csv", image_rows)
    write_csv(metrics_dir / "feature_statistics.csv", statistics)
    summary = {
        "dataset": args.dataset,
        "dataset_root": str(args.root.resolve()),
        "split": "train",
        "run_id": run_id,
        "image_limit": args.limit,
        "training_split_images": len(training),
        "processed_images": len(selected),
        "images_with_samples": len(np.unique(image_index)),
        "total_samples": len(y),
        "feature_count": X.shape[1],
        "feature_names": list(feature_names),
        "feature_groups": list(feature_groups),
        "sample_counts": counts,
        "actual_negative_ratio": negative_count / positive_count,
        "actual_hard_negative_fraction": counts["hard_negative"] / negative_count,
        "positive_label_definition": "Union of all reference boundaries on each training image",
        "sample_type_names": SAMPLE_TYPE_NAMES,
        "config": config,
        "samples_file": str(samples_file),
    }
    (metrics_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    save_sample_analysis(figures_dir, counts, statistics)

    print(f"Samples: {len(y):,}, features: {X.shape[1]}")
    for name, count in counts.items():
        print(f"{name}: {count:,}")
    print(f"NPZ:     {samples_file}")
    print(f"Metrics: {metrics_dir}")
    print(f"Figures: {figures_dir}")


if __name__ == "__main__":
    main()
