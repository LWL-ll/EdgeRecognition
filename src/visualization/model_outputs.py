"""Figures for supervised model training and full-image boundary evaluation."""

from pathlib import Path
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODEL_LABELS = {
    "logistic_regression": "Logistic regression",
    "linear_svm": "Linear SVM",
    "random_forest": "Random forest",
}
MODEL_COLORS = {
    "logistic_regression": "#3182BD",
    "linear_svm": "#E6550D",
    "random_forest": "#2CA25F",
}
DATASET_LABELS = {"biped": "BIPEDv2", "bsds500": "BSDS500"}
METRIC_COLORS = {"precision": "#3182BD", "recall": "#E6550D", "f1": "#2CA25F"}


def _candidate_label(row: dict) -> str:
    return fill(str(row["candidate_id"]).replace("_", " "), width=26)


def _parameter_label(row: dict) -> str:
    abbreviations = {
        "n_estimators": "trees",
        "max_depth": "depth",
        "min_samples_leaf": "leaf",
        "max_samples": "sample fraction",
    }
    parameters = row["parameters"]
    if not parameters:
        return _candidate_label(row)
    return fill(
        ", ".join(
            f"{abbreviations.get(key, key)}={value}"
            for key, value in parameters.items()
        ),
        width=30,
    )


def _sampled_ap_bars(
    ax: plt.Axes, rows: list[dict], title: str, labels: list[str] | None = None
) -> None:
    ax.set_title(title)
    if not rows:
        ax.set_axis_off()
        return

    scores = np.asarray([row["ap"] for row in rows], dtype=float)
    positions = np.arange(len(rows))
    colors = ["#2CA25F" if score == scores.max() else "#3182BD" for score in scores]
    bars = ax.barh(positions, scores, color=colors, height=0.62)
    ax.bar_label(bars, labels=[f"{value:.3f}" for value in scores], padding=3, fontsize=9)
    ax.set_yticks(
        positions, labels if labels is not None else [_candidate_label(row) for row in rows]
    )
    ax.invert_yaxis()
    ax.set_xlim(0, 1.10)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_xlabel("Sampled AP (image-group holdout)")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)


def _save_sampled_ap_comparison(
    path: Path, rows: list[dict], title: str
) -> None:
    fig, ax = plt.subplots(
        figsize=(9, max(4.3, 0.56 * len(rows) + 2)),
        layout="constrained",
    )
    _sampled_ap_bars(ax, rows, title)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_training_figures(
    output_dir: Path,
    feature_rows: list[dict],
    pca_rows: list[dict],
    ratio_rows: list[dict],
    hyperparameter_rows: list[dict],
) -> None:
    """Save comparisons of supervised candidates on held-out image groups."""
    output_dir.mkdir(parents=True, exist_ok=True)

    experiments = (
        ("single_group", "Single feature groups"),
        ("scale", "Gradient scales"),
        ("fusion", "Feature fusion"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), layout="constrained")
    for ax, (experiment, title) in zip(axes, experiments):
        rows = [row for row in feature_rows if row["experiment"] == experiment]
        _sampled_ap_bars(ax, rows, title)
    fig.suptitle("Feature experiments on held-out image groups", fontsize=15)
    fig.savefig(output_dir / "feature_experiments.png", dpi=150)
    plt.close(fig)

    _save_sampled_ap_comparison(
        output_dir / "pca_comparison.png", pca_rows, "Feature dimensionality and PCA"
    )
    _save_sampled_ap_comparison(
        output_dir / "sample_ratio_comparison.png", ratio_rows, "Training sample ratios"
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), layout="constrained")
    for ax, (algorithm, title) in zip(axes, MODEL_LABELS.items()):
        rows = [row for row in hyperparameter_rows if row["algorithm"] == algorithm]
        _sampled_ap_bars(ax, rows, title, [_parameter_label(row) for row in rows])
    fig.suptitle("Model hyperparameter comparison on held-out image groups", fontsize=15)
    fig.savefig(output_dir / "hyperparameter_comparison.png", dpi=150)
    plt.close(fig)


def _validation_threshold_figures(output_dir: Path, rows: list[dict]) -> None:
    fig, (f1_axis, pr_axis) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for algorithm, label in MODEL_LABELS.items():
        model_rows = sorted(
            (row for row in rows if row["algorithm"] == algorithm),
            key=lambda row: float(row["threshold"]),
        )
        if not model_rows:
            continue
        thresholds = [float(row["threshold"]) for row in model_rows]
        scores = [float(row["f1"]) for row in model_rows]
        color = MODEL_COLORS[algorithm]
        f1_axis.plot(thresholds, scores, "o-", color=color, label=label)
        best = int(np.argmax(scores))
        f1_axis.scatter(
            thresholds[best], scores[best], color=color, s=100,
            edgecolor="black", linewidth=0.8, zorder=3,
        )
        pr_axis.plot(
            [float(row["recall"]) for row in model_rows],
            [float(row["precision"]) for row in model_rows],
            "o-", color=color, label=label,
        )

    f1_axis.set(
        title="Validation threshold selection",
        xlabel="Edge probability threshold",
        ylabel="Boundary F1",
        ylim=(0, 1),
    )
    pr_axis.set(
        title="Validation boundary PR points",
        xlabel="Boundary recall",
        ylabel="Boundary precision",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    for ax in (f1_axis, pr_axis):
        ax.grid(alpha=0.2)
        ax.legend(loc="best", fontsize=9)
    fig.suptitle("BIPEDv2 full-image validation", fontsize=15)
    fig.savefig(output_dir / "validation_thresholds.png", dpi=150)
    plt.close(fig)


def _test_boundary_figure(output_dir: Path, rows: list[dict]) -> None:
    datasets = list(dict.fromkeys(row["dataset"] for row in rows))
    fig, axes = plt.subplots(
        1, len(datasets), figsize=(6.4 * len(datasets), 5), layout="constrained",
        squeeze=False,
    )
    for ax, dataset in zip(axes.flat, datasets):
        dataset_rows = {row["algorithm"]: row for row in rows if row["dataset"] == dataset}
        algorithms = [name for name in MODEL_LABELS if name in dataset_rows]
        positions = np.arange(len(algorithms))
        width = 0.24
        for offset, (metric, color) in enumerate(METRIC_COLORS.items()):
            values = [float(dataset_rows[name][metric]) for name in algorithms]
            bars = ax.bar(
                positions + (offset - 1) * width,
                values,
                width,
                label=metric.upper(),
                color=color,
            )
            ax.bar_label(
                bars, labels=[f"{value:.3f}" for value in values], padding=3, fontsize=8,
            )
        ax.set_xticks(positions, [MODEL_LABELS[name] for name in algorithms])
        ax.set_ylim(0, 1.10)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.set_title(DATASET_LABELS.get(dataset, dataset))
        ax.set_ylabel("Boundary score")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes.flat[0].legend(loc="upper right", fontsize=9)
    fig.suptitle("Full-image test boundary metrics", fontsize=15)
    fig.savefig(output_dir / "test_boundary_comparison.png", dpi=150)
    plt.close(fig)


def _test_inference_time_figure(output_dir: Path, rows: list[dict]) -> None:
    datasets = list(dict.fromkeys(row["dataset"] for row in rows))
    fig, axes = plt.subplots(
        1, len(datasets), figsize=(6.4 * len(datasets), 4.6),
        layout="constrained", squeeze=False,
    )
    for ax, dataset in zip(axes.flat, datasets):
        dataset_rows = {row["algorithm"]: row for row in rows if row["dataset"] == dataset}
        algorithms = [name for name in MODEL_LABELS if name in dataset_rows]
        positions = np.arange(len(algorithms))
        times = [float(dataset_rows[name]["mean_time_ms"]) for name in algorithms]
        bars = ax.barh(
            positions, times, color=[MODEL_COLORS[name] for name in algorithms], height=0.62
        )
        ax.bar_label(bars, labels=[f"{value:.1f} ms" for value in times], padding=4)
        ax.set_yticks(positions, [MODEL_LABELS[name] for name in algorithms])
        ax.invert_yaxis()
        ax.set_xlim(0, max(times, default=0) * 1.25 + 1)
        ax.set_xlabel("Mean time per image (ms)")
        ax.set_title(DATASET_LABELS.get(dataset, dataset))
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle("Full-image feature extraction and inference time", fontsize=15)
    fig.savefig(output_dir / "test_inference_time.png", dpi=150)
    plt.close(fig)


def save_evaluation_figures(
    output_dir: Path, validation_rows: list[dict], test_rows: list[dict]
) -> None:
    """Plot full-image validation points and independent test results."""
    output_dir.mkdir(parents=True, exist_ok=True)
    _validation_threshold_figures(output_dir, validation_rows)
    if test_rows:
        _test_boundary_figure(output_dir, test_rows)
        _test_inference_time_figure(output_dir, test_rows)
