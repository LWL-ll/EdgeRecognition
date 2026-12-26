"""Figures for random-forest edge refinement and boundary evaluation."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STAGE_LABELS = {
    "raw": "Raw threshold",
    "nms": "NMS",
    "hysteresis": "Hysteresis",
    "component": "Component filter",
    "gap": "Gap connection",
    "joint": "Joint search",
}
STAGE_COLORS = {
    "raw": "#6B7280",
    "nms": "#2563EB",
    "hysteresis": "#D97706",
    "component": "#059669",
    "gap": "#9333EA",
    "joint": "#DB2777",
}
VARIANT_LABELS = {
    "raw_rf": "Raw RF",
    "nms_only": "NMS",
    "nms_hysteresis": "NMS + hysteresis",
    "nms_hysteresis_filter": "NMS + hysteresis + filter",
    "optimized_rf": "Optimized RF",
    "without_nms": "Without NMS",
    "without_hysteresis": "Without hysteresis",
    "without_filter": "Without component filter",
    "without_gap": "Without gap connection",
}
DATASET_LABELS = {"biped": "BIPEDv2", "bsds500": "BSDS500"}
METHOD_LABELS = {
    "none": "None",
    "lab_tensor": "Lab structure tensor",
    "probability_ridge": "Probability ridge",
}
METRICS = (
    ("precision", "Precision", "#3182BD"),
    ("recall", "Recall", "#E6550D"),
    ("f1", "F1", "#2CA25F"),
)


def _variant_label(variant: str) -> str:
    return VARIANT_LABELS.get(variant, variant.replace("_", " "))


def _ordered_variants(rows: list[dict]) -> list[dict]:
    order = {name: index for index, name in enumerate(VARIANT_LABELS)}
    return sorted(rows, key=lambda row: order.get(row["variant"], len(order)))


def _save(fig, path: Path) -> None:
    try:
        fig.savefig(path, dpi=150)
    finally:
        plt.close(fig)


def save_refinement_preview(
    path: Path,
    image_bgr: np.ndarray,
    reference: np.ndarray,
    probability: np.ndarray,
    masks: dict[str, np.ndarray],
) -> None:
    """Display an image, its reference boundaries and refinement masks."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = [name for name in VARIANT_LABELS if name in masks]
    ordered.extend(name for name in masks if name not in VARIANT_LABELS)
    panels = [
        ("Original image", image_bgr[..., ::-1], None),
        ("Reference boundaries", ~reference.astype(bool), "gray"),
        ("RF edge probability (0–1)", probability, "viridis"),
    ]
    panels.extend(
        (_variant_label(name), ~masks[name].astype(bool), "gray")
        for name in ordered
    )

    columns = 4 if len(panels) >= 7 else 3
    rows = (len(panels) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows, columns, figsize=(columns * 4.0, rows * 3.0),
        layout="constrained", squeeze=False,
    )
    for ax, (title, image, cmap) in zip(axes.ravel(), panels):
        if cmap is None:
            ax.imshow(image, interpolation="nearest")
        else:
            ax.imshow(
                image, cmap=cmap, vmin=0, vmax=1,
                interpolation="hanning" if cmap == "gray" else "nearest",
            )
        ax.set_title(title)
        ax.set_axis_off()
    for ax in axes.ravel()[len(panels):]:
        ax.set_axis_off()
    fig.suptitle("Random-forest edge refinement", fontsize=14)
    _save(fig, path)


def _raw_reference(rows: list[dict]) -> dict | None:
    return next((
        row for row in rows
        if row["stage"] == "raw"
        and np.isclose(row["parameters"]["high_threshold"], 0.75)
    ), None)


def _save_validation_search(output_dir: Path, rows: list[dict]) -> None:
    fig, (score_ax, tradeoff_ax) = plt.subplots(
        1, 2, figsize=(12, 5), layout="constrained",
    )
    stages = [stage for stage in STAGE_LABELS if any(row["stage"] == stage for row in rows)]
    for index, stage in enumerate(stages):
        candidates = [row for row in rows if row["stage"] == stage]
        scores = [row["f1"] for row in candidates]
        precision = [row["precision"] for row in candidates]
        offsets = (
            np.linspace(-0.22, 0.22, len(candidates))
            if len(candidates) > 1 else np.zeros(1)
        )
        color = STAGE_COLORS[stage]
        score_ax.scatter(index + offsets, scores, color=color, s=40, alpha=0.80)
        tradeoff_ax.scatter(
            precision, scores, color=color, s=42, alpha=0.80, label=STAGE_LABELS[stage],
        )

    baseline = _raw_reference(rows)
    if baseline is not None:
        score_ax.axhline(baseline["f1"], color="#4B5563", ls="--", lw=1, label="Raw RF (0.75)")
        tradeoff_ax.axhline(baseline["f1"], color="#9CA3AF", ls="--", lw=1)
        tradeoff_ax.axvline(baseline["precision"], color="#9CA3AF", ls="--", lw=1)
        tradeoff_ax.scatter(
            baseline["precision"], baseline["f1"], marker="x",
            color="#111827", s=85, zorder=5, label="Raw RF (0.75)",
        )
        score_ax.legend(loc="best", fontsize=9)
    score_ax.set_xticks(range(len(stages)), [STAGE_LABELS[stage] for stage in stages], rotation=25)
    score_ax.set_ylabel("Boundary F1")
    score_ax.set_title("F1 of each validation candidate")
    score_ax.set_ylim(0, 1)
    score_ax.grid(axis="y", alpha=0.22)
    tradeoff_ax.set_xlabel("Boundary precision")
    tradeoff_ax.set_ylabel("Boundary F1")
    tradeoff_ax.set_title("Precision and F1 trade-off")
    tradeoff_ax.set_xlim(0, 1)
    tradeoff_ax.set_ylim(0, 1)
    tradeoff_ax.grid(alpha=0.22)
    tradeoff_ax.legend(loc="best", fontsize=8)
    fig.suptitle("BIPEDv2 validation parameter search", fontsize=14)
    _save(fig, output_dir / "validation_search.png")


def _parameter_curve(ax, rows: list[dict], x_key: str, group_key: str | None = None) -> None:
    if not rows:
        ax.text(0.5, 0.5, "No candidates", ha="center", va="center", transform=ax.transAxes)
        return
    if group_key is not None:
        series = list(dict.fromkeys(row["parameters"][group_key] for row in rows))
        for group in series:
            selected = sorted(
                (row for row in rows if row["parameters"][group_key] == group),
                key=lambda row: row["parameters"][x_key],
            )
            label = (
                METHOD_LABELS.get(group, str(group))
                if group_key == "nms_method" else f"Low/high = {float(group):g}"
            )
            ax.plot(
                [row["parameters"][x_key] for row in selected],
                [row["f1"] for row in selected],
                "o-", label=label,
            )
    else:
        selected = sorted(rows, key=lambda row: row["parameters"][x_key])
        for key, label, color in METRICS:
            ax.plot(
                [100 * row["parameters"][x_key] for row in selected],
                [row[key] for row in selected], "o-", label=label, color=color,
            )
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.22)
    ax.legend(loc="best", fontsize=8)


def _save_validation_module_search(output_dir: Path, rows: list[dict]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    definitions = (
        ("nms", "high_threshold", "nms_method", "High threshold", "NMS direction and threshold"),
        ("hysteresis", "high_threshold", "low_ratio", "High threshold", "Hysteresis thresholds"),
        ("component", "min_component_ratio", None, "Minimum component size (% of diagonal)", "Component filtering"),
        ("gap", "max_gap_ratio", None, "Maximum gap (% of diagonal)", "Gap connection"),
    )
    for ax, (stage, x_key, group_key, xlabel, title) in zip(axes.ravel(), definitions):
        selected = [row for row in rows if row["stage"] == stage]
        _parameter_curve(ax, selected, x_key, group_key)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Boundary F1" if group_key else "Boundary score")
    fig.suptitle("BIPEDv2 validation module searches", fontsize=14)
    _save(fig, output_dir / "validation_module_search.png")


def _save_ablation(output_dir: Path, rows: list[dict], filename: str, title: str) -> None:
    rows = _ordered_variants(rows)
    positions = np.arange(len(rows))
    fig, ax = plt.subplots(
        figsize=(10, max(4.0, len(rows) * 0.65)), layout="constrained",
    )
    height = 0.24
    for index, (key, label, color) in enumerate(METRICS):
        bars = ax.barh(
            positions + (index - 1) * height,
            [row[key] for row in rows], height=height,
            color=color, label=label,
        )
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
    ax.set_yticks(positions, [_variant_label(row["variant"]) for row in rows])
    ax.invert_yaxis()
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_xlim(0, 1.10)
    ax.set_xlabel("Boundary score")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.22)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=9)
    _save(fig, output_dir / filename)


def _raw_and_optimized(rows: list[dict], dataset: str) -> list[dict]:
    return [
        next(row for row in rows if row["dataset"] == dataset and row["variant"] == name)
        for name in ("raw_rf", "optimized_rf")
    ]


def _save_test_comparison(output_dir: Path, rows: list[dict]) -> None:
    datasets = [dataset for dataset in DATASET_LABELS if any(row["dataset"] == dataset for row in rows)]
    fig, axes = plt.subplots(
        1, len(datasets), figsize=(5.6 * len(datasets), 4.6),
        layout="constrained", squeeze=False,
    )
    positions = np.arange(len(METRICS))
    for ax, dataset in zip(axes.ravel(), datasets):
        pair = _raw_and_optimized(rows, dataset)
        for index, (row, color) in enumerate(zip(pair, ("#6B7280", "#2CA25F"))):
            bars = ax.bar(
                positions + (index - 0.5) * 0.35,
                [row[key] for key, _, _ in METRICS], width=0.35,
                color=color, label=_variant_label(row["variant"]),
            )
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
        ax.set_xticks(positions, [label for _, label, _ in METRICS])
        ax.set_ylim(0, 1.08)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_title(DATASET_LABELS[dataset])
        ax.set_ylabel("Boundary score")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
    fig.suptitle("Independent test sets: raw and optimized RF", fontsize=14)
    _save(fig, output_dir / "test_comparison.png")


def _save_test_runtime_components(output_dir: Path, rows: list[dict]) -> None:
    datasets = [dataset for dataset in DATASET_LABELS if any(row["dataset"] == dataset for row in rows)]
    selected = [row for dataset in datasets for row in _raw_and_optimized(rows, dataset)]
    labels = [
        f"{DATASET_LABELS[row['dataset']]}\n{_variant_label(row['variant'])}"
        for row in selected
    ]
    x = np.arange(len(selected))
    rf_time = np.asarray([row["mean_rf_ms"] for row in selected])
    post_time = np.asarray([row["mean_postprocess_ms"] for row in selected])
    total = np.asarray([row["mean_time_ms"] for row in selected])
    components = [row["mean_component_count"] for row in selected]
    fig, (time_ax, component_ax) = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    time_ax.bar(x, rf_time, color="#3182BD", label="RF inference")
    time_ax.bar(x, post_time, bottom=rf_time, color="#E6550D", label="Postprocessing")
    for index, value in enumerate(total):
        time_ax.annotate(
            f"{value:,.1f}", (index, rf_time[index] + post_time[index]),
            xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9,
        )
    time_ax.set_ylim(0, max(1, float(np.max(rf_time + post_time)) * 1.16))
    time_ax.set_xticks(x, labels, fontsize=9)
    time_ax.set_ylabel("Mean time (ms/image)")
    time_ax.set_title("Inference and refinement time")
    time_ax.legend(loc="best", fontsize=9)

    colors = ["#6B7280" if row["variant"] == "raw_rf" else "#2CA25F" for row in selected]
    bars = component_ax.bar(x, components, color=colors)
    component_ax.bar_label(bars, labels=[f"{value:,.1f}" for value in components], padding=4)
    component_ax.set_ylim(0, max(1, max(components) * 1.16))
    component_ax.set_xticks(x, labels, fontsize=9)
    component_ax.set_ylabel("Mean connected components per image")
    component_ax.set_title("Predicted component count")
    for ax in (time_ax, component_ax):
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
    fig.suptitle("Independent test sets: runtime and edge components", fontsize=14)
    _save(fig, output_dir / "test_runtime_components.png")


def save_postprocessing_figures(
    output_dir: Path,
    validation_rows: list[dict],
    ablation_rows: list[dict],
    test_rows: list[dict],
) -> None:
    """Create validation search, ablation and independent-test figures."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _save_validation_search(output_dir, validation_rows)
    _save_validation_module_search(output_dir, validation_rows)
    _save_ablation(
        output_dir, ablation_rows, "validation_ablation.png",
        "BIPEDv2 validation ablation",
    )
    biped_rows = [row for row in test_rows if row["dataset"] == "biped"]
    if len(biped_rows) > 2:
        _save_ablation(
            output_dir, biped_rows, "biped_test_ablation.png",
            "BIPEDv2 independent test: sequential refinement ablation",
        )
    _save_test_comparison(output_dir, test_rows)
    _save_test_runtime_components(output_dir, test_rows)
