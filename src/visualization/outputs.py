"""Save the baseline edge maps and experiment figures."""

from pathlib import Path

import cv2
import numpy as np


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError(f"Could not encode image: {path}")
    encoded.tofile(str(path))


def save_edge_image(path: Path, prediction: np.ndarray) -> None:
    """Write a black-edge, white-background binary image."""
    binary = np.where(prediction, 0, 255).astype(np.uint8)
    save_image(path, binary)


def save_figures(
    output_dir: Path,
    validation_rows: list[dict],
    test_rows: list[dict],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)

    labels = [row["algorithm"].upper() for row in test_rows]
    positions = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    width = 0.24
    for index, metric in enumerate(("precision", "recall", "f1")):
        values = [row[metric] for row in test_rows]
        ax.bar(positions + (index - 1) * width, values, width, label=metric.upper())
    ax.set_xticks(positions, labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Boundary score")
    ax.set_title("Traditional detectors on the test split")
    ax.legend()
    fig.savefig(output_dir / "algorithm_comparison.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for algorithm in labels:
        rows = [
            row for row in validation_rows
            if row["algorithm"].upper() == algorithm and row["default_parameters"]
        ]
        ax.plot(
            [row["preprocessing"] for row in rows],
            [row["f1"] for row in rows],
            "o-",
            label=algorithm,
        )
    ax.set_ylim(0, 1)
    ax.set_ylabel("Boundary F1")
    ax.set_xlabel("Preprocessing method")
    ax.set_title("Preprocessing comparison with fixed detector parameters")
    ax.legend()
    fig.savefig(output_dir / "preprocessing_comparison.png", dpi=150)
    plt.close(fig)

    canny = [
        row for row in validation_rows
        if row["algorithm"] == "canny" and row["preprocessing"] == "none"
    ]
    sigmas = sorted({row["params"]["sigma"] for row in canny})
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for sigma in sigmas:
        rows = sorted(
            [row for row in canny if row["params"]["sigma"] == sigma],
            key=lambda row: row["params"]["high"],
        )
        ax.plot(
            [row["params"]["high"] for row in rows],
            [row["f1"] for row in rows],
            "o-",
            label=f"sigma={sigma:g}",
        )
    ax.set_ylim(0, 1)
    ax.set_xlabel("Canny high threshold")
    ax.set_ylabel("Boundary F1")
    ax.set_title("Canny threshold and scale experiment")
    ax.legend()
    fig.savefig(output_dir / "canny_threshold_scale.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    for sigma in sigmas:
        rows = sorted(
            [row for row in canny if row["params"]["sigma"] == sigma],
            key=lambda row: row["recall"],
        )
        ax.plot(
            [row["recall"] for row in rows],
            [row["precision"] for row in rows],
            "o-",
            label=f"sigma={sigma:g}",
        )
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Recall", ylabel="Precision")
    ax.set_title("Canny validation PR points")
    ax.legend()
    fig.savefig(output_dir / "canny_pr.png", dpi=150)
    plt.close(fig)
