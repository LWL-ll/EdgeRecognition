"""Figures for feature extraction and pixel sampling experiments."""

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from src.features.extractor import FeatureResult


SAMPLE_STYLES = (
    (0, "positive", "Positive", "#2CA25F"),
    (1, "ordinary_negative", "Ordinary negative", "#3182BD"),
    (2, "hard_negative", "Hard negative", "#E6550D"),
)


def _display_limits(values: np.ndarray) -> tuple[float, float]:
    low, high = np.percentile(values, (1, 99))
    if high <= low:
        low, high = float(values.min()), float(values.max())
    if high <= low:
        high = low + 1.0
    return float(low), float(high)


def save_feature_preview(
    path: Path,
    image_bgr: np.ndarray,
    reference: np.ndarray,
    features: "FeatureResult",
    coordinates: np.ndarray,
    sample_types: np.ndarray,
) -> None:
    """Show the input, reference, representative feature maps and samples."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 4, figsize=(16, 10), layout="constrained")
    panels = axes.ravel()
    rgb = image_bgr[:, :, ::-1]

    panels[0].imshow(rgb)
    panels[0].set_title("Original")
    panels[1].imshow(~reference.astype(bool), cmap="gray", vmin=0, vmax=1)
    panels[1].set_title("Reference boundaries")

    # Prefer chromatic gradients, the nonuniform LBP bin, local variance,
    # tensor coherence and an intermediate Gaussian scale for display.
    representatives = (
        ("gradient", 0),
        ("color", 1),
        ("second_order", 0),
        ("texture", -1),
        ("statistics", -1),
        ("structure", -1),
        ("multiscale", 1),
        ("canny", 0),
    )
    for panel, (group, position) in zip(panels[2:10], representatives):
        indices = [index for index, name in enumerate(features.groups) if name == group]
        if not indices:
            panel.set_visible(False)
            continue
        index = indices[position] if len(indices) > abs(position) else indices[0]
        values = features.values[:, :, index]
        if group == "canny":
            panel.imshow(1 - values, cmap="gray", vmin=0, vmax=1)
        else:
            low, high = _display_limits(values)
            panel.imshow(values, cmap="viridis", vmin=low, vmax=high)
        panel.set_title(f"{group.replace('_', ' ').title()}\n{features.names[index]}")

    sample_panel = panels[10]
    sample_panel.imshow(rgb)
    for code, _, label, color in SAMPLE_STYLES:
        selected = coordinates[sample_types == code]
        sample_panel.scatter(
            selected[:, 1], selected[:, 0], s=5, c=color,
            alpha=0.8, linewidths=0, label=f"{label} ({len(selected):,})",
        )
    sample_panel.set_title("Sampled pixels")
    handles, labels = sample_panel.get_legend_handles_labels()
    panels[11].legend(
        handles, labels, loc="center", fontsize=10, frameon=False, markerscale=2,
    )
    for panel in panels:
        panel.set_axis_off()

    fig.suptitle(
        "Multi-feature extraction and training samples\n"
        "Continuous feature maps use individual display ranges",
        fontsize=14,
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _standardized_difference(row: dict, negative_class: str) -> float:
    values = (
        row["positive_mean"], row["positive_std"],
        row[f"{negative_class}_mean"], row[f"{negative_class}_std"],
    )
    if any(value is None for value in values):
        return np.nan
    positive_mean, positive_std, negative_mean, negative_std = values
    pooled_std = np.sqrt((positive_std ** 2 + negative_std ** 2) / 2)
    difference = positive_mean - negative_mean
    if pooled_std == 0:
        return 0.0 if difference == 0 else np.nan
    return float(difference / pooled_std)


def save_sample_analysis(
    output_dir: Path,
    counts: dict[str, int],
    feature_stats: list[dict],
) -> None:
    """Plot training sample counts and descriptive feature separation."""
    output_dir.mkdir(parents=True, exist_ok=True)

    labels = [style[2] for style in SAMPLE_STYLES]
    colors = [style[3] for style in SAMPLE_STYLES]
    values = [counts[style[1]] for style in SAMPLE_STYLES]
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    bars = ax.bar(labels, values, color=colors, width=0.62)
    ax.bar_label(bars, labels=[f"{value:,}" for value in values], padding=4)
    ax.set_ylim(0, max(values, default=0) * 1.15 + 1)
    ax.set_ylabel("Pixel count")
    ax.set_title("Training sample distribution")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.savefig(output_dir / "training_sample_distribution.png", dpi=150)
    plt.close(fig)

    positions = np.arange(len(feature_stats))
    all_negatives = [
        _standardized_difference(row, "negative") for row in feature_stats
    ]
    hard_negatives = [
        _standardized_difference(row, "hard_negative") for row in feature_stats
    ]
    fig, ax = plt.subplots(
        figsize=(11, max(5.5, len(feature_stats) * 0.33)), layout="constrained"
    )
    ax.barh(
        positions - 0.18, all_negatives, height=0.34,
        color="#3182BD", label="Positive vs. all negatives",
    )
    ax.barh(
        positions + 0.18, hard_negatives, height=0.34,
        color="#E6550D", label="Positive vs. hard negatives",
    )
    ax.set_yticks(positions, [f"{row['group']} / {row['feature']}" for row in feature_stats])
    ax.invert_yaxis()
    ax.axvline(0, color="#444444", linewidth=0.8)
    ax.set_xlabel("Signed mean difference / pooled standard deviation")
    ax.set_title("Descriptive feature separation")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(loc="best")
    fig.savefig(output_dir / "feature_distribution.png", dpi=150)
    plt.close(fig)
