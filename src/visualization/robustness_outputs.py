"""Figures for corruption robustness and three-algorithm comparisons."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


DATASET_LABELS = {"biped": "BIPEDv2", "bsds500": "BSDS500"}
ALGORITHMS = {
    "canny": ("Canny", "#D97706", "o"),
    "raw_rf": ("Raw RF", "#2563EB", "s"),
    "optimized_rf": ("Optimized RF", "#059669", "^"),
}
FAMILIES = {
    "noise": ("Gaussian noise", "Noise sigma (intensity levels)", 0),
    "lighting": ("Brightness shift", "Brightness offset (intensity levels)", 0),
    "contrast": ("Reduced contrast", "Contrast factor", 1),
    "blur": ("Gaussian blur", "Blur sigma (pixels)", 0),
}


def _save(fig, path: Path) -> None:
    try:
        fig.savefig(path, dpi=150)
    finally:
        plt.close(fig)


def save_robustness_preview(
    path: Path,
    original_bgr: np.ndarray,
    distorted_bgr: np.ndarray,
    reference: np.ndarray,
    masks: dict[str, np.ndarray],
    condition_label: str,
) -> None:
    """Show the original, corrupted input, reference and three binary masks."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    panels = [
        ("Original image", original_bgr[..., ::-1], False),
        ("Corrupted input", distorted_bgr[..., ::-1], False),
        ("Reference boundaries", ~reference.astype(bool), True),
    ]
    panels.extend(
        (label, ~masks[algorithm].astype(bool), True)
        for algorithm, (label, _, _) in ALGORITHMS.items()
    )

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7), layout="constrained")
    for ax, (title, image, binary) in zip(axes.ravel(), panels):
        if binary:
            ax.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="hanning")
        else:
            ax.imshow(image, interpolation="hanning")
        ax.set_title(title)
        ax.set_axis_off()
    fig.suptitle(f"Edge detection robustness — {condition_label}", fontsize=14)
    _save(fig, path)


def _dataset_caption(rows: list[dict], dataset: str) -> str:
    clean = next(
        row for row in rows
        if row["dataset"] == dataset and row["family"] == "clean"
    )
    image_count = clean.get("image_count")
    if image_count is None:
        return f"{DATASET_LABELS[dataset]} test set"
    return f"{DATASET_LABELS[dataset]} · {int(image_count)} test images"


def _tick_label(family: str, value: float, clean_value: float) -> str:
    if np.isclose(value, clean_value):
        return f"{value:g}\nClean"
    if family == "lighting":
        return f"{value:+g}"
    return f"{value:g}"


def _save_metric_curves(
    output_dir: Path, rows: list[dict], metric: str, metric_label: str,
) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharey=True, layout="constrained")
    for dataset_index, dataset in enumerate(DATASET_LABELS):
        for family_index, (family, (title, xlabel, clean_value)) in enumerate(FAMILIES.items()):
            ax = axes[dataset_index, family_index]
            clean_rows = {
                row["algorithm"]: row for row in rows
                if row["dataset"] == dataset and row["family"] == "clean"
            }
            selected = [
                row for row in rows if row["dataset"] == dataset and row["family"] == family
            ]
            ticks = sorted({clean_value} | {float(row["parameter_value"]) for row in selected})

            for algorithm, (label, color, marker) in ALGORITHMS.items():
                values = [(clean_value, float(clean_rows[algorithm][metric]))]
                values.extend(
                    (float(row["parameter_value"]), float(row[metric]))
                    for row in selected if row["algorithm"] == algorithm
                )
                values.sort(key=lambda pair: pair[0])
                ax.plot(
                    [pair[0] for pair in values], [pair[1] for pair in values],
                    color=color, marker=marker, linewidth=1.8, markersize=5, label=label,
                )
            ax.axvline(clean_value, color="#9CA3AF", linewidth=1, linestyle="--", zorder=0)
            ax.set_xticks(ticks, [_tick_label(family, value, clean_value) for value in ticks])
            ax.set_ylim(0, 1.02)
            ax.set_xlabel(xlabel)
            ax.set_title(f"{DATASET_LABELS[dataset]} · {title}", fontsize=11)
            ax.grid(axis="y", alpha=0.22)
            if family_index == 0:
                ax.set_ylabel(f"Boundary {metric_label}")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(ALGORITHMS), frameon=False)
    captions = " | ".join(_dataset_caption(rows, dataset) for dataset in DATASET_LABELS)
    fig.suptitle(f"Robustness: boundary {metric_label}\n{captions}", fontsize=14)
    _save(fig, output_dir / f"robustness_{metric}_curves.png")


def _save_family_retention(output_dir: Path, rows: list[dict]) -> None:
    indexed = {(row["dataset"], row["algorithm"], row["family"]): row for row in rows}
    positions = np.arange(len(FAMILIES))
    width = 0.24
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained", sharey="row")
    for dataset_index, (dataset, dataset_label) in enumerate(DATASET_LABELS.items()):
        retention_ax, delta_ax = axes[:, dataset_index]
        for algorithm_index, (algorithm, (label, color, _)) in enumerate(ALGORITHMS.items()):
            selected = [indexed[(dataset, algorithm, family)] for family in FAMILIES]
            x = positions + (algorithm_index - 1) * width
            ratios = [
                np.nan if row["mean_f1_retention"] is None else float(row["mean_f1_retention"]) * 100
                for row in selected
            ]
            deltas = [float(row["mean_f1_delta"]) * 100 for row in selected]
            retention_ax.bar(x, ratios, width=width, color=color, label=label)
            delta_ax.bar(x, deltas, width=width, color=color, label=label)
            for position, ratio in zip(x, ratios):
                if not np.isfinite(ratio):
                    retention_ax.annotate("N/A", (position, 0), xytext=(0, 4),
                                          textcoords="offset points", ha="center", fontsize=8)

        retention_ax.axhline(100, color="#6B7280", linestyle="--", linewidth=1)
        retention_ax.set_ylim(bottom=0)
        retention_ax.set_ylabel("F1 retained (%)")
        retention_ax.set_title(f"{dataset_label} · retention by family")
        delta_ax.axhline(0, color="#6B7280", linestyle="--", linewidth=1)
        delta_ax.set_ylabel("F1 change (percentage points)")
        delta_ax.set_title(f"{dataset_label} · change from clean")
        for ax in (retention_ax, delta_ax):
            ax.set_xticks(positions, [name.title() for name in FAMILIES])
            ax.grid(axis="y", alpha=0.22)
            ax.set_axisbelow(True)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(ALGORITHMS), frameon=False)
    fig.suptitle("Mean robustness within each interference family", fontsize=14)
    _save(fig, output_dir / "robustness_family_retention.png")


def _save_overall_comparison(output_dir: Path, rows: list[dict]) -> None:
    indexed = {(row["dataset"], row["algorithm"]): row for row in rows}
    positions = np.arange(len(ALGORITHMS))
    labels = [label for label, _, _ in ALGORITHMS.values()]
    colors = [color for _, color, _ in ALGORITHMS.values()]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), layout="constrained")
    for dataset_index, (dataset, dataset_label) in enumerate(DATASET_LABELS.items()):
        score_ax, time_ax = axes[dataset_index]
        selected = [indexed[(dataset, algorithm)] for algorithm in ALGORITHMS]
        width = 0.35
        clean = score_ax.bar(
            positions - width / 2, [float(row["clean_f1"]) for row in selected], width=width,
            color="#FFFFFF", edgecolor=colors, linewidth=1.5, hatch="///",
        )
        corrupted = score_ax.bar(
            positions + width / 2, [float(row["mean_f1"]) for row in selected],
            width=width, color=colors,
        )
        score_ax.bar_label(clean, fmt="%.3f", padding=3, fontsize=9)
        score_ax.bar_label(corrupted, fmt="%.3f", padding=3, fontsize=9)
        score_ax.legend(handles=[
            Patch(facecolor="#FFFFFF", edgecolor="#6B7280", hatch="///", label="Clean"),
            Patch(facecolor="#6B7280", label="Four-family mean"),
        ], loc="upper right", fontsize=9)
        score_ax.set_xticks(positions, labels)
        score_ax.set_ylim(0, 1.08)
        score_ax.set_ylabel("Boundary F1")
        score_ax.set_title(f"{dataset_label} · overall F1")
        score_ax.grid(axis="y", alpha=0.22)
        score_ax.set_axisbelow(True)

        runtimes = np.asarray([float(row["mean_time_ms"]) for row in selected])
        log_scale = bool(np.all(runtimes > 0) and runtimes.max() / runtimes.min() > 10)
        for index, (runtime, color) in enumerate(zip(runtimes, colors)):
            time_ax.scatter(runtime, index, color=color, s=70, zorder=2)
            time_ax.annotate(f"{runtime:,.1f}", (runtime, index), xytext=(5, 0),
                             textcoords="offset points", ha="left", va="center", fontsize=9)
        if log_scale:
            time_ax.set_xscale("log")
            time_ax.set_xlim(runtimes.min() * 0.7, runtimes.max() * 2.5)
        else:
            time_ax.set_xlim(0, max(float(runtimes.max()) * 1.38, 1))
        time_ax.set_yticks(positions, labels)
        time_ax.set_ylim(-0.5, len(positions) - 0.5)
        time_ax.invert_yaxis()
        time_ax.set_xlabel("Mean time (ms/image)" + (" · log scale" if log_scale else ""))
        time_ax.set_title(f"{dataset_label} · corrupted-image runtime")
        time_ax.grid(axis="x", alpha=0.22)
    fig.suptitle("Overall robustness and efficiency (four interference families equally weighted)",
                 fontsize=14)
    _save(fig, output_dir / "robustness_overall_comparison.png")


def save_robustness_figures(
    output_dir: Path,
    condition_rows: list[dict],
    family_rows: list[dict],
    overall_rows: list[dict],
) -> None:
    """Create corruption curves, family degradation and overall comparisons."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for metric, label in (("f1", "F1"), ("precision", "Precision"), ("recall", "Recall")):
        _save_metric_curves(output_dir, condition_rows, metric, label)
    _save_family_retention(output_dir, family_rows)
    _save_overall_comparison(output_dir, overall_rows)
