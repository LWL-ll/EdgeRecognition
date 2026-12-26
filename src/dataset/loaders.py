from dataclasses import dataclass, replace
from pathlib import Path
import math
import random

import cv2
import numpy as np
from scipy.io import loadmat
from scipy.sparse import issparse


@dataclass(frozen=True)
class Sample:
    dataset: str
    split: str
    image_id: str
    image_path: Path
    annotation_path: Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MASK_EXTENSIONS = {".png", ".bmp", ".tif", ".tiff"}


def _locate_layout(
    root: Path, marker: str, sibling: str, splits: tuple[str, ...]
) -> Path:
    """Find the directory containing two sibling dataset folders."""
    def has_splits(path: Path) -> bool:
        return all(
            (path / folder / split).is_dir()
            for folder in (marker, sibling)
            for split in splits
        )

    if has_splits(root):
        return root

    candidates = sorted(
        path.parent
        for path in root.rglob(marker)
        if path.is_dir() and has_splits(path.parent)
    )
    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly one {marker}/{sibling} dataset layout under "
            f"{root}, found {len(candidates)}."
        )
    return candidates[0]


def _index_files(
    folder: Path, extensions: set[str], *, exclude_augmented: bool = False
) -> dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {folder}")

    index = {}
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue
        relative = path.relative_to(folder)
        if exclude_augmented and any(
            part.lower() in {"aug", "augmented"} for part in relative.parts[:-1]
        ):
            continue
        key = relative.with_suffix("").as_posix().casefold()
        if key in index:
            raise ValueError(f"Duplicate sample identifier: {index[key]} and {path}")
        index[key] = path

    if not index:
        raise ValueError(f"No dataset files found in {folder}")
    return index


def _pair_samples(
    dataset: str,
    split: str,
    image_folder: Path,
    annotation_folder: Path,
    annotation_extensions: set[str],
    *,
    exclude_augmented: bool = False,
) -> list[Sample]:
    images = _index_files(
        image_folder, IMAGE_EXTENSIONS, exclude_augmented=exclude_augmented
    )
    annotations = _index_files(
        annotation_folder, annotation_extensions, exclude_augmented=exclude_augmented
    )

    missing = sorted(images.keys() - annotations.keys())
    unpaired = sorted(annotations.keys() - images.keys())
    if missing or unpaired:
        raise ValueError(
            f"Unmatched files in {dataset}/{split}: "
            f"missing annotations ({len(missing)}): {missing[:5]}; "
            f"missing images ({len(unpaired)}): {unpaired[:5]}"
        )

    samples = []
    sample_ids = set()
    for key in sorted(images):
        relative = images[key].relative_to(image_folder).with_suffix("")
        image_id = "__".join(relative.parts)
        if image_id.casefold() in sample_ids:
            raise ValueError(f"Duplicate output image identifier: {image_id}")
        sample_ids.add(image_id.casefold())
        samples.append(
            Sample(dataset, split, image_id, images[key], annotations[key])
        )
    return samples


def discover_dataset(
    dataset: str, root: Path, seed: int = 42, val_fraction: float = 0.2
) -> list[Sample]:
    """Discover original images and their annotations in the official layouts."""
    if dataset not in {"biped", "bsds500"}:
        raise ValueError(f"Unsupported dataset: {dataset}")
    if not 0 <= val_fraction < 1:
        raise ValueError("val_fraction must be in [0, 1).")

    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    if dataset == "biped":
        layout = _locate_layout(root, "imgs", "edge_maps", ("train", "test"))
        training = _pair_samples(
            dataset, "train", layout / "imgs" / "train",
            layout / "edge_maps" / "train", MASK_EXTENSIONS,
            exclude_augmented=True,
        )
        testing = _pair_samples(
            dataset, "test", layout / "imgs" / "test",
            layout / "edge_maps" / "test", MASK_EXTENSIONS,
            exclude_augmented=True,
        )

        # Only the original official training split is shuffled and subdivided.
        indices = list(range(len(training)))
        random.Random(seed).shuffle(indices)
        validation_count = min(math.ceil(len(training) * val_fraction), len(training) - 1)
        validation_indices = set(indices[:validation_count])
        train = [sample for i, sample in enumerate(training) if i not in validation_indices]
        val = [replace(sample, split="val") for i, sample in enumerate(training)
               if i in validation_indices]
        return train + val + testing

    layout = _locate_layout(root, "images", "groundTruth", ("train", "val", "test"))
    return [
        sample
        for split in ("train", "val", "test")
        for sample in _pair_samples(
            dataset, split, layout / "images" / split,
            layout / "groundTruth" / split, {".mat"},
        )
    ]


def _read_cv_image(path: Path, flags: int) -> np.ndarray:
    # imdecode accepts a byte buffer, including files with Unicode Windows paths.
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        raise ValueError(f"Empty image file: {path}")
    image = cv2.imdecode(data, flags)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def _load_bsds_boundaries(path: Path) -> list[np.ndarray]:
    mat = loadmat(path, struct_as_record=False, squeeze_me=False)
    if "groundTruth" not in mat:
        raise ValueError(f"Missing groundTruth in {path}")

    annotations = []
    for entry in mat["groundTruth"].ravel():
        while isinstance(entry, np.ndarray) and entry.dtype == object and entry.size == 1:
            entry = entry.item()
        boundary = getattr(entry, "Boundaries", None)
        if boundary is None:
            raise ValueError(f"Missing Boundaries in an annotation in {path}")
        if issparse(boundary):
            boundary = boundary.toarray()
        annotations.append(np.asarray(boundary) > 0)

    if not annotations:
        raise ValueError(f"No human boundary annotations found in {path}")
    return annotations


def load_sample(sample: Sample) -> tuple[np.ndarray, list[np.ndarray]]:
    """Load a uint8 BGR image and the original boolean boundary map(s)."""
    if not sample.image_path.is_file():
        raise FileNotFoundError(f"Image missing: {sample.image_path}")
    if not sample.annotation_path.is_file():
        raise FileNotFoundError(f"Annotation missing: {sample.annotation_path}")

    image = _read_cv_image(sample.image_path, cv2.IMREAD_COLOR)
    if sample.dataset == "biped":
        annotations = [_read_cv_image(sample.annotation_path, cv2.IMREAD_GRAYSCALE) > 0]
    elif sample.dataset == "bsds500":
        annotations = _load_bsds_boundaries(sample.annotation_path)
    else:
        raise ValueError(f"Unsupported dataset: {sample.dataset}")

    for annotation in annotations:
        if annotation.shape != image.shape[:2]:
            raise ValueError(
                f"Image/annotation shape mismatch for {sample.image_id}: "
                f"{image.shape[:2]} versus {annotation.shape}"
            )
    return image, annotations
