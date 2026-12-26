"""Optimize random-forest edge refinement on validation, then evaluate frozen settings."""

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from itertools import product
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from experiments.run_baselines import score_row, write_csv
from src.dataset.loaders import Sample, discover_dataset, load_sample
from src.evaluation.boundary import BoundaryCounts, evaluate
from src.models.probability_cache import ProbabilityCache
from src.postprocessing.edge_refinement import prepare_score_map, refine_from_scores
from src.visualization.outputs import save_edge_image, save_image
from src.visualization.postprocessing_outputs import (
    save_postprocessing_figures, save_refinement_preview,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STAGED_VARIANTS = (
    "raw_rf", "nms_only", "nms_hysteresis", "nms_hysteresis_filter", "optimized_rf",
)


@dataclass(frozen=True)
class Candidate:
    identifier: str
    stage: str
    parameters: dict

    @property
    def key(self) -> tuple:
        return tuple(sorted(self.parameters.items()))

    def metadata(self) -> dict:
        return {
            "candidate_id": self.identifier,
            "stage": self.stage,
            "variant": self.identifier,
            "parameters": self.parameters,
        }


def raw_parameters(threshold: float) -> dict:
    return {
        "nms_method": "none",
        "high_threshold": threshold,
        "low_ratio": 1.0,
        "min_component_ratio": 0.0,
        "max_gap_ratio": 0.0,
    }


def postprocessing_row(
    counts: BoundaryCounts,
    rf_seconds: float,
    post_seconds: float,
    components: int,
    pixels: int,
    image_count: int,
) -> dict:
    return {
        **score_row(counts, rf_seconds + post_seconds, image_count),
        "mean_rf_ms": rf_seconds * 1000 / image_count,
        "mean_postprocess_ms": post_seconds * 1000 / image_count,
        "mean_component_count": components / image_count,
        "mean_pixels_per_component": counts.prediction_total / components if components else 0.0,
        "predicted_edge_fraction": counts.prediction_total / pixels,
    }


def evaluate_candidates(
    samples: list[Sample],
    candidates: list[Candidate],
    cache: ProbabilityCache,
    config: dict,
    image_dir: Path | None = None,
) -> tuple[list[dict], list[dict]]:
    if not samples or not candidates:
        raise ValueError("Evaluation requires at least one image and candidate.")

    dataset, split = samples[0].dataset, samples[0].split
    totals = {candidate.identifier: BoundaryCounts() for candidate in candidates}
    rf_times = {candidate.identifier: 0.0 for candidate in candidates}
    post_times = {candidate.identifier: 0.0 for candidate in candidates}
    component_totals = {candidate.identifier: 0 for candidate in candidates}
    total_pixels = 0
    image_rows = []

    for index, sample in enumerate(samples):
        image, annotations = load_sample(sample)
        probability, rf_seconds = cache.get(sample, image)
        total_pixels += probability.size
        prepared = {}
        computed = {}
        previews = {}
        save_examples = image_dir is not None and index < config["example_count"]
        image_name = f"{index + 1:03d}_{re.sub(r'[^a-zA-Z0-9_-]', '_', sample.image_id)}"

        if save_examples:
            reference = np.logical_or.reduce(annotations)
            save_image(image_dir / "input" / f"{image_name}.png", image)
            save_edge_image(image_dir / "reference" / f"{image_name}.png", reference)
            save_image(
                image_dir / "probability" / f"{image_name}.png",
                np.rint(probability * 255).astype(np.uint8),
            )

        for candidate in candidates:
            settings = candidate.parameters
            method = settings["nms_method"]
            if method not in prepared:
                start = perf_counter()
                scores = prepare_score_map(
                    image, probability, method, config["nms_sigma"], config["nms_step"],
                )
                prepared[method] = (scores, perf_counter() - start)

            if candidate.key not in computed:
                scores, nms_seconds = prepared[method]
                start = perf_counter()
                prediction = refine_from_scores(scores, probability, settings, config)
                post_seconds = nms_seconds + perf_counter() - start
                if prediction.dtype != np.bool_ or prediction.shape != probability.shape:
                    raise ValueError(f"Invalid mask from {candidate.identifier}")
                counts = evaluate(prediction, annotations, config["boundary_tolerance"])
                components = cv2.connectedComponents(
                    prediction.astype(np.uint8), connectivity=8,
                )[0] - 1
                computed[candidate.key] = (prediction, counts, post_seconds, components)

            prediction, counts, post_seconds, components = computed[candidate.key]
            totals[candidate.identifier] += counts
            rf_times[candidate.identifier] += rf_seconds
            post_times[candidate.identifier] += post_seconds
            component_totals[candidate.identifier] += components
            image_rows.append({
                "dataset": dataset,
                "split": split,
                "image_id": sample.image_id,
                **candidate.metadata(),
                **postprocessing_row(
                    counts, rf_seconds, post_seconds, components, probability.size, 1,
                ),
            })
            if save_examples:
                save_edge_image(
                    image_dir / candidate.identifier / f"{image_name}.png", prediction,
                )
                if candidate.identifier in STAGED_VARIANTS:
                    previews[candidate.identifier] = prediction

        if save_examples and previews:
            save_refinement_preview(
                image_dir / "comparison" / f"{image_name}.png",
                image, reference, probability, previews,
            )
        if (index + 1) % 10 == 0 or index + 1 == len(samples):
            print(
                f"{dataset}/{split} ({candidates[0].stage}): {index + 1}/{len(samples)} images",
                flush=True,
            )

    summary = [
        {
            "dataset": dataset,
            "split": split,
            **candidate.metadata(),
            **postprocessing_row(
                totals[candidate.identifier],
                rf_times[candidate.identifier],
                post_times[candidate.identifier],
                component_totals[candidate.identifier],
                total_pixels,
                len(samples),
            ),
        }
        for candidate in candidates
    ]
    return image_rows, summary


class ValidationSearch:
    """Reuse validation measurements whenever two stages request identical settings."""

    def __init__(self, samples: list[Sample], cache: ProbabilityCache, config: dict):
        self.samples = samples
        self.cache = cache
        self.config = config
        self.measurements = {}

    def run(self, candidates: list[Candidate]) -> tuple[list[dict], list[dict]]:
        fresh = {}
        for candidate in candidates:
            if candidate.key not in self.measurements:
                fresh.setdefault(candidate.key, candidate)

        if fresh:
            rows, summary = evaluate_candidates(
                self.samples, list(fresh.values()), self.cache, self.config,
            )
            rows_by_id = defaultdict(list)
            for row in rows:
                rows_by_id[row["candidate_id"]].append(row)
            summary_by_id = {row["candidate_id"]: row for row in summary}
            for key, candidate in fresh.items():
                self.measurements[key] = (
                    rows_by_id[candidate.identifier],
                    summary_by_id[candidate.identifier],
                )

        stage_rows, stage_summary = [], []
        for candidate in candidates:
            measured_rows, measured_summary = self.measurements[candidate.key]
            reused = measured_summary["candidate_id"] != candidate.identifier
            stage_rows.extend(
                {**row, **candidate.metadata(), "reused_measurement": reused}
                for row in measured_rows
            )
            stage_summary.append({
                **measured_summary, **candidate.metadata(), "reused_measurement": reused,
            })
        return stage_rows, stage_summary


def rank(row: dict) -> tuple[float, float]:
    return row["f1"], row["precision"]


def best_candidate(rows: list[dict]) -> dict:
    return max(rows, key=rank)


def run_search(search: ValidationSearch, config: dict) -> tuple[list[dict], list[dict], dict, dict]:
    all_rows, all_summary = [], []

    def collect(candidates: list[Candidate]) -> list[dict]:
        rows, summary = search.run(candidates)
        all_rows.extend(rows)
        all_summary.extend(summary)
        best = best_candidate(summary)
        print(
            f"{candidates[0].stage}: {best['candidate_id']} "
            f"P={best['precision']:.4f} F1={best['f1']:.4f}",
            flush=True,
        )
        return summary

    raw = collect([
        Candidate(f"raw_{threshold:g}", "raw", raw_parameters(threshold))
        for threshold in config["raw_threshold_candidates"]
    ])
    baseline = next(
        row for row in raw if row["parameters"]["high_threshold"] == config["raw_threshold"]
    )
    nms = collect([
        Candidate(
            f"nms_{method}_{threshold:g}", "nms",
            {**raw_parameters(threshold), "nms_method": method},
        )
        for method, threshold in product(config["nms_methods"], config["nms_thresholds"])
    ])
    nms_method = best_candidate(nms)["parameters"]["nms_method"]
    hysteresis = collect([
        Candidate(
            f"hysteresis_{high:g}_{ratio:g}", "hysteresis",
            {**raw_parameters(high), "nms_method": nms_method, "low_ratio": ratio},
        )
        for high, ratio in product(
            config["hysteresis_high_thresholds"], config["hysteresis_low_ratios"],
        )
    ])

    core = nms + hysteresis
    best_core = best_candidate(core)["parameters"]
    components = collect([
        Candidate(
            f"component_{ratio:g}", "component",
            {**best_core, "min_component_ratio": ratio},
        )
        for ratio in config["component_ratios"]
    ])
    best_component = best_candidate(components)["parameters"]
    gaps = collect([
        Candidate(
            f"gap_{ratio:g}", "gap",
            {**best_component, "max_gap_ratio": ratio},
        )
        for ratio in config["gap_ratios"]
    ])

    top_count = config["joint_top_count"]
    top_core = sorted(core, key=rank, reverse=True)[:top_count]
    top_components = sorted(components, key=rank, reverse=True)[:top_count]
    top_gaps = sorted(gaps, key=rank, reverse=True)[:top_count]
    joint = [
        Candidate(
            f"joint_{index:02d}", "joint",
            {
                **core_row["parameters"],
                "min_component_ratio": component_row["parameters"]["min_component_ratio"],
                "max_gap_ratio": gap_row["parameters"]["max_gap_ratio"],
            },
        )
        for index, (core_row, component_row, gap_row) in enumerate(
            product(top_core, top_components, top_gaps), start=1,
        )
    ]
    collect(joint)

    improved = [
        row for row in all_summary
        if row["precision"] > baseline["precision"] and row["f1"] > baseline["f1"]
    ]
    selected = best_candidate(improved or all_summary)
    return all_rows, all_summary, baseline, selected


def ablation_candidates(settings: dict, raw_threshold: float) -> list[Candidate]:
    staged = [
        ("raw_rf", raw_parameters(raw_threshold)),
        ("nms_only", {**settings, "low_ratio": 1.0, "min_component_ratio": 0.0, "max_gap_ratio": 0.0}),
        ("nms_hysteresis", {**settings, "min_component_ratio": 0.0, "max_gap_ratio": 0.0}),
        ("nms_hysteresis_filter", {**settings, "max_gap_ratio": 0.0}),
        ("optimized_rf", settings),
        ("without_nms", {**settings, "nms_method": "none"}),
        ("without_hysteresis", {**settings, "low_ratio": 1.0}),
        ("without_filter", {**settings, "min_component_ratio": 0.0}),
        ("without_gap", {**settings, "max_gap_ratio": 0.0}),
    ]
    return [Candidate(name, "ablation", parameters) for name, parameters in staged]


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--biped-root", required=True, type=Path)
    parser.add_argument("--bsds-root", required=True, type=Path)
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "postprocessing.json",
    )
    parser.add_argument("--limit", type=int, help="Limit each evaluation split for a smoke run.")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    config = json.loads(args.config.read_text(encoding="utf-8"))
    biped = discover_dataset(
        "biped", args.biped_root, config["seed"], config["validation_fraction"],
    )
    bsds = discover_dataset(
        "bsds500", args.bsds_root, config["seed"], config["validation_fraction"],
    )
    validation = [sample for sample in biped if sample.split == "val"][:args.limit]
    biped_test = [sample for sample in biped if sample.split == "test"][:args.limit]
    bsds_test = [sample for sample in bsds if sample.split == "test"][:args.limit]
    training_count = sum(sample.split == "train" for sample in biped)
    if not validation or not biped_test or not bsds_test:
        raise ValueError("Each evaluation split must contain images.")

    run_id = f"rf_postprocessing_{datetime.now():%Y%m%d_%H%M%S_%f}"
    cache_dir = PROJECT_ROOT / "results" / "cache" / "postprocessing" / run_id
    metrics_dir = PROJECT_ROOT / "results" / "metrics" / "postprocessing" / run_id
    images_dir = PROJECT_ROOT / "results" / "images" / "postprocessing" / run_id
    figures_dir = PROJECT_ROOT / "results" / "figures" / "postprocessing" / run_id
    cache = ProbabilityCache(cache_dir, args.model_dir, config["prediction_batch_size"])
    model = cache.model_metadata
    if model["training_image_count"] != training_count:
        raise ValueError("Refinement requires the full BIPED training checkpoint.")
    for field in ("seed", "validation_fraction"):
        if model["training_config"][field] != config[field]:
            raise ValueError(f"Checkpoint and evaluation split configuration mismatch: {field}")

    metrics_dir.mkdir(parents=True)
    write_json(metrics_dir / "run_config.json", {
        "run_id": run_id,
        "model_dir": str(args.model_dir.resolve()),
        "model": model,
        "biped_root": str(args.biped_root.resolve()),
        "bsds_root": str(args.bsds_root.resolve()),
        "cache_dir": str(cache_dir),
        "image_limit": args.limit,
        "validation_images": len(validation),
        "biped_test_images": len(biped_test),
        "bsds500_test_images": len(bsds_test),
        "config": config,
    })

    search = ValidationSearch(validation, cache, config)
    validation_rows, validation_summary, baseline, selected = run_search(search, config)
    write_csv(metrics_dir / "validation_per_image.csv", validation_rows)
    write_csv(metrics_dir / "validation_candidates.csv", validation_summary)
    improved_on_validation = (
        selected["precision"] > baseline["precision"] and selected["f1"] > baseline["f1"]
    )
    write_json(metrics_dir / "selected_config.json", {
        "selection_rule": "Maximize validation F1 among candidates with higher precision and F1 than raw RF; otherwise use the best validation F1",
        "improved_both_on_validation": improved_on_validation,
        "baseline": baseline,
        "selected": selected,
        "settings": selected["parameters"],
        "config": config,
    })
    print(
        f"Selected {selected['candidate_id']}: "
        f"P={selected['precision']:.4f} F1={selected['f1']:.4f}; "
        f"both improved={improved_on_validation}",
        flush=True,
    )

    ablations = ablation_candidates(selected["parameters"], config["raw_threshold"])
    ablation_rows, ablation_summary = search.run(ablations)
    write_csv(metrics_dir / "ablation_validation_per_image.csv", ablation_rows)
    write_csv(metrics_dir / "ablation_validation_summary.csv", ablation_summary)

    test_rows, test_summary = [], []
    for samples, variants in (
        (biped_test, STAGED_VARIANTS),
        (bsds_test, ("raw_rf", "optimized_rf")),
    ):
        dataset = samples[0].dataset
        candidates = [
            Candidate(candidate.identifier, "test", candidate.parameters)
            for candidate in ablations if candidate.identifier in variants
        ]
        rows, summary = evaluate_candidates(
            samples, candidates, cache, config, images_dir / dataset / "test",
        )
        test_rows.extend(rows)
        test_summary.extend(summary)
        for row in summary:
            print(
                f"{dataset} {row['variant']}: P={row['precision']:.4f} "
                f"R={row['recall']:.4f} F1={row['f1']:.4f} "
                f"post={row['mean_postprocess_ms']:.2f}ms",
                flush=True,
            )

    write_csv(metrics_dir / "test_per_image.csv", test_rows)
    write_csv(metrics_dir / "test_summary.csv", test_summary)
    comparison = [
        row for row in test_summary if row["variant"] in {"raw_rf", "optimized_rf"}
    ]
    write_csv(metrics_dir / "baseline_comparison.csv", comparison)
    outcomes = {}
    for dataset in ("biped", "bsds500"):
        raw = next(row for row in comparison if row["dataset"] == dataset and row["variant"] == "raw_rf")
        optimized = next(
            row for row in comparison if row["dataset"] == dataset and row["variant"] == "optimized_rf"
        )
        outcomes[dataset] = {
            "precision_gain": optimized["precision"] - raw["precision"],
            "recall_gain": optimized["recall"] - raw["recall"],
            "f1_gain": optimized["f1"] - raw["f1"],
            "precision_and_f1_improved": (
                optimized["precision"] > raw["precision"] and optimized["f1"] > raw["f1"]
            ),
        }
    write_json(metrics_dir / "outcomes.json", outcomes)
    cache.finish()
    save_postprocessing_figures(figures_dir, validation_summary, ablation_summary, test_summary)
    print(f"Cache:   {cache_dir}")
    print(f"Metrics: {metrics_dir}")
    print(f"Images:  {images_dir}")
    print(f"Figures: {figures_dir}")


if __name__ == "__main__":
    main()
