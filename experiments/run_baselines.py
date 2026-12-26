"""Run validation experiments and compare selected detectors on the test split."""

import argparse
import csv
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter

from src.dataset.loaders import Sample, discover_dataset, load_sample
from src.detectors.traditional import detect
from src.evaluation.boundary import BoundaryCounts, evaluate
from src.preprocessing.filters import preprocess
from src.visualization.outputs import save_edge_image, save_figures, save_image


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Candidate:
    identifier: str
    algorithm: str
    preprocessing: str
    params: dict
    default_parameters: bool

    def metadata(self) -> dict:
        return {
            "candidate_id": self.identifier,
            "algorithm": self.algorithm,
            "preprocessing": self.preprocessing,
            "params": self.params,
            "default_parameters": self.default_parameters,
        }


def build_candidates(config: dict) -> list[Candidate]:
    candidates = []
    for algorithm, parameters in config["algorithms"].items():
        for index, params in enumerate(parameters):
            candidates.append(Candidate(
                f"{algorithm}_{index + 1:02d}",
                algorithm, "none", params, index == 0,
            ))
        for method in config["preprocessing"]:
            if method != "none":
                candidates.append(Candidate(
                    f"{algorithm}_{method}", algorithm, method, parameters[0], True,
                ))
    return candidates


def score_row(counts: BoundaryCounts, elapsed: float, image_count: int) -> dict:
    return {
        "matched_prediction": counts.matched_prediction,
        "prediction_total": counts.prediction_total,
        "matched_reference": counts.matched_reference,
        "reference_total": counts.reference_total,
        "precision": counts.precision,
        "recall": counts.recall,
        "f1": counts.f1,
        "mean_time_ms": elapsed * 1000 / image_count,
        "image_count": image_count,
    }


def evaluate_split(
    samples: list[Sample],
    candidates: list[Candidate],
    tolerance: float,
    image_dir: Path,
    example_count: int,
) -> tuple[list[dict], list[dict]]:
    if not samples:
        raise ValueError("The requested split contains no images.")

    totals = {candidate.identifier: BoundaryCounts() for candidate in candidates}
    runtimes = {candidate.identifier: 0.0 for candidate in candidates}
    image_rows = []
    methods = sorted({candidate.preprocessing for candidate in candidates})
    split = samples[0].split

    for index, sample in enumerate(samples):
        image, annotations = load_sample(sample)
        prepared = {}
        preprocessing_times = {}
        for method in methods:
            start = perf_counter()
            prepared[method] = preprocess(image, method)
            preprocessing_times[method] = perf_counter() - start

        save_examples = index < example_count
        image_name = f"{index + 1:03d}_{re.sub(r'[^a-zA-Z0-9_-]', '_', sample.image_id)}"
        if save_examples:
            save_image(image_dir / "input" / f"{image_name}.png", image)
            for annotation_index, annotation in enumerate(annotations, start=1):
                save_edge_image(
                    image_dir / "reference" / f"{image_name}_{annotation_index}.png",
                    annotation,
                )

        for candidate in candidates:
            start = perf_counter()
            prediction = detect(
                prepared[candidate.preprocessing],
                candidate.algorithm,
                candidate.params,
            )
            elapsed = preprocessing_times[candidate.preprocessing] + perf_counter() - start
            counts = evaluate(prediction, annotations, tolerance)
            totals[candidate.identifier] += counts
            runtimes[candidate.identifier] += elapsed
            image_rows.append({
                "dataset": sample.dataset,
                "split": sample.split,
                "image_id": sample.image_id,
                **candidate.metadata(),
                **score_row(counts, elapsed, 1),
            })
            if save_examples:
                save_edge_image(
                    image_dir / candidate.identifier / f"{image_name}.png",
                    prediction,
                )

        if (index + 1) % 10 == 0 or index + 1 == len(samples):
            print(f"{split}: {index + 1}/{len(samples)} images", flush=True)

    summary = [
        {
            "dataset": samples[0].dataset,
            "split": split,
            **candidate.metadata(),
            **score_row(
                totals[candidate.identifier],
                runtimes[candidate.identifier],
                len(samples),
            ),
        }
        for candidate in candidates
    ]
    return image_rows, summary


def select_candidates(
    candidates: list[Candidate],
    summary: list[dict],
) -> list[Candidate]:
    scores = {row["candidate_id"]: row["f1"] for row in summary}
    algorithms = dict.fromkeys(candidate.algorithm for candidate in candidates)
    return [
        max(
            (candidate for candidate in candidates if candidate.algorithm == algorithm),
            key=lambda candidate: scores[candidate.identifier],
        )
        for algorithm in algorithms
    ]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows available for {path.name}")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, ensure_ascii=False, sort_keys=True)
                if isinstance(value, dict) else value
                for key, value in row.items()
            })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("biped", "bsds500"), required=True)
    parser.add_argument("--root", required=True, type=Path, help="Dataset directory")
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "baseline.json"
    )
    parser.add_argument("--limit", type=int, help="Small validation and test smoke run")
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be a positive integer")

    config = json.loads(args.config.read_text(encoding="utf-8"))
    samples = discover_dataset(
        args.dataset, args.root, config["seed"], config["validation_fraction"]
    )
    validation = [sample for sample in samples if sample.split == "val"][:args.limit]
    test = [sample for sample in samples if sample.split == "test"][:args.limit]
    if not validation or not test:
        raise ValueError("Both validation and test splits must contain images.")

    if not args.skip_plots:
        try:
            import matplotlib  # noqa: F401
        except ImportError as error:
            raise RuntimeError(
                "Matplotlib is required for charts; use --skip-plots for a data-only run."
            ) from error

    run_id = f"{args.dataset}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    metrics_dir = PROJECT_ROOT / "results" / "metrics" / run_id
    images_dir = PROJECT_ROOT / "results" / "images" / run_id
    figures_dir = PROJECT_ROOT / "results" / "figures" / run_id
    metrics_dir.mkdir(parents=True)

    candidates = build_candidates(config)
    validation_rows, validation_summary = evaluate_split(
        validation, candidates, config["boundary_tolerance"],
        images_dir / "val", config["example_count"],
    )
    write_csv(metrics_dir / "validation_per_image.csv", validation_rows)
    write_csv(metrics_dir / "validation_summary.csv", validation_summary)
    write_csv(metrics_dir / "preprocessing_comparison.csv", [
        row for row in validation_summary if row["default_parameters"]
    ])
    write_csv(metrics_dir / "canny_threshold_scale.csv", [
        row for row in validation_summary
        if row["algorithm"] == "canny" and row["preprocessing"] == "none"
    ])
    selected = select_candidates(candidates, validation_summary)

    run_metadata = {
        "dataset": args.dataset,
        "dataset_root": str(args.root.resolve()),
        "run_id": run_id,
        "image_limit": args.limit,
        "validation_images": len(validation),
        "test_images": len(test),
        "config": config,
        "selected_detectors": [candidate.metadata() for candidate in selected],
    }
    (metrics_dir / "run_config.json").write_text(
        json.dumps(run_metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    test_rows, test_summary = evaluate_split(
        test, selected, config["boundary_tolerance"],
        images_dir / "test", config["example_count"],
    )
    write_csv(metrics_dir / "test_per_image.csv", test_rows)
    write_csv(metrics_dir / "test_summary.csv", test_summary)
    if not args.skip_plots:
        save_figures(figures_dir, validation_summary, test_summary)

    for row in test_summary:
        print(
            f"{row['algorithm'].upper()}  "
            f"P={row['precision']:.4f}  R={row['recall']:.4f}  "
            f"F1={row['f1']:.4f}  time={row['mean_time_ms']:.2f} ms"
        )
    print(f"Metrics: {metrics_dir}")
    print(f"Images:  {images_dir}")
    if not args.skip_plots:
        print(f"Figures: {figures_dir}")


if __name__ == "__main__":
    main()
