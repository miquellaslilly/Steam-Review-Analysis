"""Compare saved scientific outputs independently of publication timestamps."""

import json
from itertools import zip_longest
from math import isclose
from pathlib import Path

from .artifacts import file_hash, json_bytes, write_bytes, write_jsonl
from .h2 import save_csv


FIELDS = {
    "P2-02": ("settings", "features", "splits", "selected_model", "validation", "test", "test_selection", "corpus"),
    "P2-03": ("policy", "arms", "aspect_test"),
    "P2-04": ("settings", "situations", "associations", "main_case", "known_recommendation", "divergences"),
    "P2-05": ("time_field", "boundaries_hours", "time_issues", "groups"),
    "P2-06": ("sample", "a_document_metrics", "local_comparison", "b_aspects", "disagreements"),
    "P2-07": ("cohorts", "by_playtime", "by_negative_aspect", "holdout_check"),
    "P2-08": ("procedure", "kmeans", "clustering_cpu_threads", "classical_settings", "sample", "methods", "word2vec_epoch_loss"),
    "P2-09": ("settings", "min_known_train_support", "definition", "splits", "methods", "rare_aspects"),
    "P2-10": ("settings", "selection", "cohorts", "limited_periods", "after_supervised_fit"),
    "P2-11": ("applied", "audit_errors", "reviews", "games", "report_app_id"),
}
TOLERANCE = 1e-10


def flatten(value: object, key: str = "") -> dict[str, object]:
    if isinstance(value, dict) and value:
        return {name: entry for field, child in sorted(value.items())
                for name, entry in flatten(child, f"{key}.{field}" if key else field).items()}
    if isinstance(value, (tuple, list)) and value:
        return {name: entry for i, child in enumerate(value)
                for name, entry in flatten(child, f"{key}[{i}]").items()}
    return {key: value}


def equal(before: object, after: object) -> bool:
    if isinstance(before, float) and isinstance(after, float):
        return isclose(before, after, rel_tol=0, abs_tol=TOLERANCE)
    if isinstance(before, dict) and isinstance(after, dict):
        return before.keys() == after.keys() and all(equal(value, after[key]) for key, value in before.items())
    if isinstance(before, (list, tuple)) and isinstance(after, (list, tuple)):
        return len(before) == len(after) and all(equal(x, y) for x, y in zip(before, after, strict=True))
    return type(before) is type(after) and before == after


def equivalent_jsonl(before: Path, after: Path) -> bool:
    with before.open() as first, after.open() as second:
        return all(left is not None and right is not None and equal(json.loads(left), json.loads(right))
                   for left, right in zip_longest(first, second))


def compare_outputs(directory: Path, references: dict, replay: dict) -> tuple[dict, list[dict]]:
    metrics, artifacts, stage_status = [], [], {}
    for stage, (path, new) in replay.items():
        original, old = references[stage]
        fields = (*FIELDS[stage], "seed", "app_id")
        previous = flatten({key: old[key] for key in fields})
        current = flatten({key: new[key] for key in fields})
        stage_metrics = [{
            "stage": stage, "metric": key, "reference": previous.get(key), "replay": current.get(key),
            "match": key in previous and key in current and equal(previous[key], current[key]),
        } for key in sorted(previous.keys() | current.keys())]
        stage_files = []
        targets = old["artifacts_sha256"].keys() | new["artifacts_sha256"].keys()
        for name in sorted(targets):
            if not name.endswith((".csv", ".jsonl", ".png")):
                continue
            old_hash = old["artifacts_sha256"].get(name)
            new_hash = new["artifacts_sha256"].get(name)
            if old_hash and file_hash(original / name) != old_hash:
                raise ValueError(f"{stage} reference artifact differs from its manifest: {name}")
            if new_hash and file_hash(path / name) != new_hash:
                raise ValueError(f"{stage} replay artifact differs from its manifest: {name}")
            if old_hash == new_hash:
                status = "identical"
            elif old_hash and new_hash and name.endswith(".jsonl") and equivalent_jsonl(original / name, path / name):
                status = "equal_with_tolerance"
            else:
                status = "different"
            stage_files.append({"stage": stage, "artifact": name, "reference_sha256": old_hash,
                                "replay_sha256": new_hash, "status": status})
        metrics.extend(stage_metrics)
        artifacts.extend(stage_files)
        stage_status[stage] = {
            "metric_fields": len(stage_metrics), "different_metrics": sum(not row["match"] for row in stage_metrics),
            "artifacts": len(stage_files), "identical": sum(row["status"] == "identical" for row in stage_files),
            "different_data": sum(row["status"] == "different" and not row["artifact"].endswith(".png") for row in stage_files),
            "different_figures": sum(row["status"] == "different" and row["artifact"].endswith(".png") for row in stage_files),
        }
    save_csv(directory / "metrics_comparison.csv", metrics)
    save_csv(directory / "artifact_comparison.csv", artifacts)
    differences = [row for row in metrics if not row["match"]]
    write_jsonl(directory / "metric_differences.jsonl", differences)
    write_bytes(directory / "comparison.json", json_bytes(stage_status))
    return stage_status, differences
