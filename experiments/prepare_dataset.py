import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.dataset.loaders import discover_dataset, load_sample


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and summarize an edge dataset.")
    parser.add_argument("--dataset", required=True, choices=("biped", "bsds500"))
    parser.add_argument("--root", required=True, type=Path, help="Extracted dataset directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.2,
                        help="Fraction of BIPED training images used for validation")
    args = parser.parse_args()

    samples = discover_dataset(args.dataset, args.root, args.seed, args.val_fraction)
    rows = []
    split_stats = {
        split: {"images": 0, "annotations": 0, "edge_pixels": 0, "total_pixels": 0}
        for split in ("train", "val", "test")
    }

    for sample in samples:
        image, annotations = load_sample(sample)
        height, width = image.shape[:2]
        union = np.logical_or.reduce(annotations)
        edge_pixels = int(np.count_nonzero(union))
        total_pixels = height * width
        rows.append({
            "dataset": sample.dataset,
            "split": sample.split,
            "image_id": sample.image_id,
            "image_path": str(sample.image_path),
            "annotation_path": str(sample.annotation_path),
            "height": height,
            "width": width,
            "annotation_count": len(annotations),
            "edge_pixels": edge_pixels,
            "total_pixels": total_pixels,
            "edge_fraction": edge_pixels / total_pixels,
        })

        stats = split_stats[sample.split]
        stats["images"] += 1
        stats["annotations"] += len(annotations)
        stats["edge_pixels"] += edge_pixels
        stats["total_pixels"] += total_pixels

    for stats in split_stats.values():
        total = stats["total_pixels"]
        stats["edge_fraction"] = stats["edge_pixels"] / total if total else 0.0

    summary = {
        "dataset": args.dataset,
        "root": str(args.root.expanduser().resolve()),
        "seed": args.seed,
        "val_fraction": args.val_fraction if args.dataset == "biped" else None,
        "total_images": len(samples),
        "edge_fraction_definition": "Fraction covered by the union of all annotation maps",
        "splits": split_stats,
    }

    # Save statistics only after every image/annotation pair has been validated.
    output_dir = PROJECT_ROOT / "results" / "metrics"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / f"{args.dataset}_manifest.csv"
    summary_path = output_dir / f"{args.dataset}_summary.json"
    with manifest.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Validated {len(samples)} images from {args.dataset}")
    print(f"Manifest: {manifest}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
