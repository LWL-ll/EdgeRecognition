"""Compare sampled-pixel models and save three full-training classifiers."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import joblib
import numpy as np

from src.models.training import (
    ALGORITHMS, fit_final_model, load_training_data, run_training_experiments,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def write_csv(path: Path, rows: list[dict]) -> None:
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, ensure_ascii=False, sort_keys=True)
                if isinstance(value, (dict, list, tuple)) else value
                for key, value in row.items()
            })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True, type=Path, help="BIPED training_samples.npz")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "models.json")
    parser.add_argument("--limit-images", type=int, help="Use the first N image groups for a smoke run")
    args = parser.parse_args()
    if args.limit_images is not None and args.limit_images <= 0:
        parser.error("--limit-images must be positive")

    config = json.loads(args.config.read_text(encoding="utf-8"))
    data = load_training_data(args.samples, args.limit_images)
    if (
        data.sample_config["seed"] != config["seed"]
        or data.sample_config["validation_fraction"] != config["validation_fraction"]
    ):
        raise ValueError("Model and sample configurations must use the same BIPED image split.")
    image_count = len(np.unique(data.image_index))
    if image_count < config["calibration_folds"]:
        raise ValueError("Too few image groups for the configured SVM calibration folds.")
    feature_config = data.sample_config["features"]
    training_config = {**config, "sample_config": data.sample_config, "image_limit": args.limit_images}

    run_id = f"biped_{datetime.now():%Y%m%d_%H%M%S_%f}"
    checkpoint_dir = PROJECT_ROOT / "checkpoints" / "model_training" / run_id
    metrics_dir = PROJECT_ROOT / "results" / "metrics" / "model_training" / run_id
    figures_dir = PROJECT_ROOT / "results" / "figures" / "model_training" / run_id
    checkpoint_dir.mkdir(parents=True)
    metrics_dir.mkdir(parents=True)
    figures_dir.mkdir(parents=True)

    print(f"BIPED training: {image_count} image groups, {len(data.y):,} pixels", flush=True)
    experiments = run_training_experiments(data, config)
    write_csv(metrics_dir / "feature_experiments.csv", experiments.feature_rows)
    write_csv(metrics_dir / "pca_experiments.csv", experiments.pca_rows)
    write_csv(metrics_dir / "sampling_ratio_experiments.csv", experiments.ratio_rows)
    write_csv(metrics_dir / "hyperparameter_experiments.csv", experiments.hyperparameter_rows)

    model_rows = []
    for algorithm in ALGORITHMS:
        parameters = experiments.selected_parameters[algorithm]
        print(f"Retraining {algorithm} with {parameters} on all selected image groups", flush=True)
        model, fit_seconds = fit_final_model(data, algorithm, parameters, config)
        if not np.array_equal(model.classes_, [0, 1]):
            raise ValueError(f"Unexpected class order for {algorithm}.")
        checkpoint_file = checkpoint_dir / f"{algorithm}.joblib"
        bundle = {
            "algorithm": algorithm,
            "model": model,
            "feature_names": data.feature_names,
            "feature_groups": data.feature_groups,
            "feature_config": feature_config,
            "dataset": "biped",
            "selected_parameters": parameters,
            "training_image_count": image_count,
            "training_samples": len(data.y),
            "training_config": training_config,
        }
        joblib.dump(bundle, checkpoint_file, compress=3)
        row = {
            "algorithm": algorithm,
            "selected_parameters": parameters,
            "training_images": image_count,
            "training_samples": len(data.y),
            "feature_count": len(data.feature_names),
            "fit_seconds": fit_seconds,
            "model_size_bytes": checkpoint_file.stat().st_size,
            "model_file": str(checkpoint_file),
        }
        model_rows.append(row)
        print(f"Saved {algorithm}: {fit_seconds:.2f}s, {row['model_size_bytes'] / (1024 * 1024):.2f} MiB", flush=True)

    write_csv(metrics_dir / "trained_models.csv", model_rows)
    summary = {
        "run_id": run_id,
        "dataset": "biped",
        "split": "train",
        "samples_file": str(args.samples.resolve()),
        "image_limit": args.limit_images,
        "training_images": image_count,
        "training_samples": len(data.y),
        "training_image_ids": [data.image_ids[index] for index in np.unique(data.image_index)],
        "tuning_image_ids": [data.image_ids[index] for index in experiments.tuning_groups],
        "heldout_image_ids": [data.image_ids[index] for index in experiments.heldout_groups],
        "tuning_samples": experiments.tuning_samples,
        "heldout_samples": experiments.heldout_samples,
        "feature_names": list(data.feature_names),
        "feature_groups": list(data.feature_groups),
        "selected_parameters": experiments.selected_parameters,
        "models": model_rows,
        "config": training_config,
        "selection_metric": "Sampled average precision on held-out BIPED training image groups",
        "sampled_decision_thresholds": {"logistic_regression": 0.5, "random_forest": 0.5, "linear_svm": 0.0},
    }
    (metrics_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8",
    )

    from src.visualization.model_outputs import save_training_figures

    save_training_figures(
        figures_dir, experiments.feature_rows, experiments.pca_rows,
        experiments.ratio_rows, experiments.hyperparameter_rows,
    )
    print(f"Checkpoints: {checkpoint_dir}", flush=True)
    print(f"Metrics:     {metrics_dir}", flush=True)
    print(f"Figures:     {figures_dir}", flush=True)


if __name__ == "__main__":
    main()
