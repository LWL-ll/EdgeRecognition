"""Summarize condition-wise degradation and equally weighted corruption families."""

from collections import defaultdict
from math import isfinite
from statistics import mean


ALGORITHMS = ("canny", "raw_rf", "optimized_rf")
FAMILIES = ("noise", "lighting", "contrast", "blur")


def _validate_row(row: dict) -> None:
    if row["dataset"] not in {"biped", "bsds500"} or row["algorithm"] not in ALGORITHMS:
        raise ValueError("Unknown dataset or detector in robustness results.")
    if row["family"] not in ("clean", *FAMILIES):
        raise ValueError(f"Unknown corruption family: {row['family']}")
    for field in ("precision", "recall", "f1", "predicted_edge_fraction"):
        value = row[field]
        if not isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid {field} for {row['condition_id']}")
    for field in ("mean_time_ms", "mean_component_count", "model_size_bytes"):
        value = row[field]
        if not isfinite(value) or value < 0:
            raise ValueError(f"Invalid {field} for {row['condition_id']}")
    if row["image_count"] <= 0 or not isfinite(row["parameter_value"]):
        raise ValueError("Invalid image count or corruption parameter.")


def _optional_mean(values: list[float | None]) -> float | None:
    available = [value for value in values if value is not None]
    return mean(available) if available else None


def summarize_robustness(
    summary_rows: list[dict],
) -> tuple[list[dict], list[dict], list[dict]]:
    """Return condition, family and equal-family-weighted overall summaries."""
    if not summary_rows:
        raise ValueError("No robustness results to summarize.")

    groups = defaultdict(list)
    definitions = {}
    for row in summary_rows:
        _validate_row(row)
        group = (row["dataset"], row["algorithm"])
        groups[group].append(row)
        condition = row["condition_id"]
        definition = (
            row["family"], row["parameter_name"], row["parameter_value"],
            row["condition_label"],
        )
        if condition in definitions and definitions[condition] != definition:
            raise ValueError(f"Inconsistent condition definition: {condition}")
        definitions[condition] = definition

    baselines = {}
    expected_conditions = set(definitions)
    dataset_counts = {}
    for dataset in dict.fromkeys(row["dataset"] for row in summary_rows):
        if {algorithm for name, algorithm in groups if name == dataset} != set(ALGORITHMS):
            raise ValueError(f"Incomplete detector coverage for {dataset}.")

    for group, rows in groups.items():
        identifiers = [row["condition_id"] for row in rows]
        if len(set(identifiers)) != len(identifiers) or set(identifiers) != expected_conditions:
            raise ValueError(f"Duplicate or missing corruption conditions for {group}.")
        clean = [row for row in rows if row["family"] == "clean"]
        if len(clean) != 1 or {row["family"] for row in rows} != {"clean", *FAMILIES}:
            raise ValueError(f"Missing clean reference or corruption family for {group}.")
        baseline = clean[0]
        if any(row["image_count"] != baseline["image_count"] for row in rows):
            raise ValueError(f"Image count changes between conditions for {group}.")
        if any(row["model_size_bytes"] != baseline["model_size_bytes"] for row in rows):
            raise ValueError(f"Model size changes between conditions for {group}.")
        previous_count = dataset_counts.setdefault(group[0], baseline["image_count"])
        if previous_count != baseline["image_count"]:
            raise ValueError(f"Image count changes between algorithms for {group[0]}.")
        baselines[group] = baseline

    condition_rows = []
    grouped_conditions = defaultdict(list)
    for row in summary_rows:
        group = (row["dataset"], row["algorithm"])
        clean = baselines[group]
        enriched = {
            **row,
            "clean_precision": clean["precision"],
            "clean_recall": clean["recall"],
            "clean_f1": clean["f1"],
            "precision_delta": row["precision"] - clean["precision"],
            "recall_delta": row["recall"] - clean["recall"],
            "f1_delta": row["f1"] - clean["f1"],
            "f1_retention": row["f1"] / clean["f1"] if clean["f1"] > 0 else None,
        }
        condition_rows.append(enriched)
        if row["family"] != "clean":
            grouped_conditions[group + (row["family"],)].append(enriched)

    averaged_fields = {
        "mean_precision": "precision",
        "mean_recall": "recall",
        "mean_f1": "f1",
        "mean_precision_delta": "precision_delta",
        "mean_recall_delta": "recall_delta",
        "mean_f1_delta": "f1_delta",
        "mean_f1_retention": "f1_retention",
        "mean_time_ms": "mean_time_ms",
        "mean_component_count": "mean_component_count",
        "mean_predicted_edge_fraction": "predicted_edge_fraction",
    }
    family_rows = []
    overall_rows = []
    for (dataset, algorithm), clean in baselines.items():
        common = {
            "dataset": dataset,
            "algorithm": algorithm,
            "image_count": clean["image_count"],
            "clean_precision": clean["precision"],
            "clean_recall": clean["recall"],
            "clean_f1": clean["f1"],
            "model_size_bytes": clean["model_size_bytes"],
        }
        families = []
        for family in FAMILIES:
            rows = grouped_conditions[(dataset, algorithm, family)]
            record = {
                **common,
                "family": family,
                "condition_count": len(rows),
                **{
                    name: _optional_mean([row[field] for row in rows])
                    for name, field in averaged_fields.items()
                },
            }
            families.append(record)
        family_rows.extend(families)
        overall_rows.append({
            **common,
            "family_count": len(families),
            "condition_count": sum(row["condition_count"] for row in families),
            **{
                name: _optional_mean([row[name] for row in families])
                for name in averaged_fields
            },
        })

    return condition_rows, family_rows, overall_rows
