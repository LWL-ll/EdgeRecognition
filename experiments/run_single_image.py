"""Run the integrated edge recognition system on one image."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from src.detectors.system import DEFAULT_CONFIG, EdgeRecognitionSystem, decode_image
from src.visualization.outputs import save_edge_image, save_image


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="Input image file")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--canny-profile", choices=("biped", "bsds500"))
    args = parser.parse_args()

    image = decode_image(args.image.read_bytes())
    system = EdgeRecognitionSystem(args.config)
    result = system.recognize(image, args.canny_profile)

    run_id = f"image_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output_dir = PROJECT_ROOT / "results" / "images" / "demo" / run_id
    output_dir.mkdir(parents=True)
    save_image(output_dir / "original.png", image)
    save_image(
        output_dir / "rf_probability.png",
        np.rint(result.probability * 255).astype(np.uint8),
    )
    for algorithm, mask in result.masks.items():
        save_edge_image(output_dir / f"{algorithm}.png", mask)

    summary = {
        "run_id": run_id,
        "input_file": str(args.image.resolve()),
        "height": image.shape[0],
        "width": image.shape[1],
        "canny_profile": result.canny_profile,
        "model": system.model_metadata,
        "postprocessing_settings": system.postprocessing_settings,
        "elapsed_ms": result.elapsed_ms,
        "rf_inference_ms": result.rf_inference_ms,
        "refinement_ms": result.refinement_ms,
        "outputs": ["original.png", "rf_probability.png", *(
            f"{algorithm}.png" for algorithm in result.masks
        )],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    for algorithm, elapsed in result.elapsed_ms.items():
        print(f"{algorithm}: {elapsed:.2f} ms")
    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
