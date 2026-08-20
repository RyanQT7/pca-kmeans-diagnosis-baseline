#!/usr/bin/env python3
"""Leakage-safe case-level PCA + initialized K-Means baseline."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


LABELS = ("l1", "l2", "fiber")
SIDES = ("l1", "l2", "l3", "l4")
SERIES = (
    "bias", "rxpower", "txpower", "media_snr", "host_snr", "serdes_snr",
    "transmission",
)
SCALARS = ("Temperature", "Voltage", "Lane number")
STATUS_FIELDS = ("RxLOL", "TxLOL", "TxLOS", "RxLOS")
STAT_NAMES = ("mean", "std", "min", "max", "median", "q25", "q75", "range", "slope", "delta", "n")


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _numeric_leaves(value: Any) -> list[float]:
    result: list[float] = []
    if isinstance(value, dict):
        for child in value.values():
            result.extend(_numeric_leaves(child))
    elif isinstance(value, list):
        for child in value:
            result.extend(_numeric_leaves(child))
    else:
        number = _number(value)
        if number is not None:
            result.append(number)
    return result


def _status_number(value: Any) -> float | None:
    number = _number(value)
    if number is not None:
        return number
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes", "on", "up", "alarm", "异常", "是"}:
            return 1.0
        if text in {"0", "false", "no", "off", "down", "normal", "正常", "否"}:
            return 0.0
    return None


def _stats(values: list[float]) -> list[float]:
    if not values:
        return [float("nan")] * (len(STAT_NAMES) - 1) + [0.0]
    a = np.asarray(values, dtype=float)
    if len(a) > 1:
        x = np.arange(len(a), dtype=float)
        slope = float(np.polyfit(x, a, 1)[0])
    else:
        slope = 0.0
    return [
        float(np.mean(a)),
        float(np.std(a)),
        float(np.min(a)),
        float(np.max(a)),
        float(np.median(a)),
        float(np.quantile(a, 0.25)),
        float(np.quantile(a, 0.75)),
        float(np.max(a) - np.min(a)),
        slope,
        float(a[-1] - a[0]),
        float(len(a)),
    ]


def _path_values(data: dict[str, Any], metric: str, key: str) -> list[float]:
    outer = data.get(metric)
    if not isinstance(outer, dict):
        return []
    return _numeric_leaves(outer.get(key))


def extract_features(data: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    """Create a fixed numeric vector without using label-bearing metadata.

    The canonical l1..l4 positions and both link directions are used for every
    case. Missing positions become NaN and are imputed inside each OOF fold.
    """
    values: list[float] = []
    names: list[str] = []
    for metric in SERIES:
        keys = SIDES if metric != "transmission" else ("l1-l2", "l2-l1", "l3-l4", "l4-l3")
        for key in keys:
            stats = _stats(_path_values(data, metric, key))
            for stat_name, value in zip(STAT_NAMES, stats):
                values.append(value)
                names.append(f"{metric}.{key}.{stat_name}")
    for metric in SCALARS:
        outer = data.get(metric)
        for side in SIDES:
            raw = outer.get(side) if isinstance(outer, dict) else None
            stats = _stats(_numeric_leaves(raw))
            for stat_name, value in zip(STAT_NAMES, stats):
                values.append(value)
                names.append(f"{metric}.{side}.{stat_name}")
    for metric in STATUS_FIELDS:
        outer = data.get(metric)
        for side in SIDES:
            raw = outer.get(side) if isinstance(outer, dict) else None
            vals: list[float] = []
            if isinstance(raw, dict):
                for item in raw.values():
                    parsed = _status_number(item)
                    if parsed is not None:
                        vals.append(parsed)
            else:
                parsed = _status_number(raw)
                if parsed is not None:
                    vals.append(parsed)
            # Status fields are already event-like; the same fixed summary is
            # useful for both scalar and lane-wise encodings.
            stats = _stats(vals)
            for stat_name, value in zip(STAT_NAMES, stats):
                values.append(value)
                names.append(f"{metric}.{side}.{stat_name}")
    return np.asarray(values, dtype=float), names


def load_cases(data_root: Path) -> list[dict[str, Any]]:
    roots = [data_root / "data1", data_root / "data2"]
    if not any(root.is_dir() for root in roots):
        roots = [data_root]
    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    for root in roots:
        for path in sorted(root.glob("*/*.json")):
            case_id = path.stem
            if case_id in seen:
                raise ValueError(f"duplicate case_id: {case_id}")
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(f"case is not an object: {path}")
            source_label = data.get("label")
            if source_label == "fiber":
                true_label = "fiber"
            else:
                endpoint_map = data.get("link_side_ip_interface_map")
                endpoint = endpoint_map.get(source_label) if isinstance(endpoint_map, dict) else None
                endpoint_text = str(endpoint).upper()
                if "400G" in endpoint_text:
                    true_label = "l1"
                elif "200G" in endpoint_text:
                    true_label = "l2"
                else:
                    raise ValueError(f"JSON label cannot be mapped to 400G/200G for {case_id}")
            observable = {key: value for key, value in data.items() if key != "label"}
            seen.add(case_id)
            cases.append({"case_id": case_id, "true_label": true_label, "data": observable})
    cases.sort(key=lambda item: item["case_id"])
    if not cases:
        raise ValueError(f"no labelled JSON cases found below {data_root}")
    return cases


def _label_mapping(train_z: np.ndarray, train_y: np.ndarray, centers: np.ndarray) -> dict[int, str]:
    km = KMeans(
        n_clusters=3,
        init=centers,
        n_init=1,
        random_state=0,
        max_iter=300,
        algorithm="lloyd",
    )
    km.fit(train_z)
    cluster_ids = km.labels_
    counts = np.zeros((3, 3), dtype=int)
    for cluster, label in zip(cluster_ids, train_y):
        counts[int(cluster), LABELS.index(str(label))] += 1
    rows, cols = linear_sum_assignment(-counts)
    mapping = {int(row): LABELS[int(col)] for row, col in zip(rows, cols)}
    # The assignment is complete for a legal three-class fold. Be explicit in
    # case a future sklearn version returns an unusual result.
    if len(mapping) != 3:
        remaining = [label for label in LABELS if label not in mapping.values()]
        for cluster in range(3):
            mapping.setdefault(cluster, remaining.pop(0))
    return mapping, km


def run_oof(cases: list[dict[str, Any]], seed: int, requested_splits: int, pca_components: int) -> tuple[list[str], dict[str, Any]]:
    matrix = []
    feature_names: list[str] = []
    for case in cases:
        vector, names = extract_features(case["data"])
        matrix.append(vector)
        if not feature_names:
            feature_names = names
        elif names != feature_names:
            raise AssertionError("feature schema changed between cases")
    X = np.vstack(matrix)
    y = np.asarray([case["true_label"] for case in cases], dtype=object)
    counts = {label: int(np.sum(y == label)) for label in LABELS}
    n_splits = min(requested_splits, min(counts.values()))
    if n_splits < 2:
        raise ValueError(f"not enough samples for stratified OOF: {counts}")
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    predictions = np.empty(len(cases), dtype=object)
    fold_info: list[dict[str, Any]] = []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y), start=1):
        imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
        scaler = StandardScaler()
        train_imputed = imputer.fit_transform(X[train_idx])
        test_imputed = imputer.transform(X[test_idx])
        train_scaled = scaler.fit_transform(train_imputed)
        test_scaled = scaler.transform(test_imputed)
        components = min(pca_components, train_scaled.shape[0] - 1, train_scaled.shape[1])
        if components < 1:
            raise ValueError("PCA has no legal component in a fold")
        pca = PCA(n_components=components, svd_solver="full", random_state=seed)
        train_z = pca.fit_transform(train_scaled)
        test_z = pca.transform(test_scaled)
        refs = np.vstack([
            np.mean(train_z[y[train_idx] == label], axis=0) for label in LABELS
        ])
        mapping, km = _label_mapping(train_z, y[train_idx], refs)
        test_clusters = km.predict(test_z)
        predictions[test_idx] = [mapping[int(cluster)] for cluster in test_clusters]
        fold_info.append({
            "fold": fold,
            "train_cases": int(len(train_idx)),
            "test_cases": int(len(test_idx)),
            "pca_components": int(components),
            "train_reference_counts": {label: int(np.sum(y[train_idx] == label)) for label in LABELS},
            "cluster_to_label": {str(key): value for key, value in sorted(mapping.items())},
            "explained_variance_ratio_sum": float(np.sum(pca.explained_variance_ratio_)),
        })
    if any(value not in LABELS for value in predictions):
        raise AssertionError("OOF prediction contains an invalid diagnosis")
    return predictions.tolist(), {
        "n_cases": len(cases),
        "label_counts": counts,
        "n_splits": n_splits,
        "seed": seed,
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "folds": fold_info,
    }


def score_frame(frame: pd.DataFrame) -> str:
    y_true = frame["true_label"].tolist()
    y_pred = frame["diagnosis_root_cause"].tolist()
    cm = confusion_matrix(y_true, y_pred, labels=list(LABELS))
    report = classification_report(y_true, y_pred, labels=list(LABELS), target_names=list(LABELS), digits=6, zero_division=0)
    lines = [
        "PCA + initialized K-Means scores",
        f"Accuracy: {accuracy_score(y_true, y_pred):.6f}",
        f"Macro Precision: {precision_score(y_true, y_pred, labels=list(LABELS), average='macro', zero_division=0):.6f}",
        f"Macro Recall: {recall_score(y_true, y_pred, labels=list(LABELS), average='macro', zero_division=0):.6f}",
        f"Macro F1: {f1_score(y_true, y_pred, labels=list(LABELS), average='macro', zero_division=0):.6f}",
        "",
        report.rstrip(),
        "",
        "Confusion Matrix (rows=true, columns=predicted; order=l1,l2,fiber):",
        "                  l1      l2   fiber",
    ]
    lines.extend(f"{label:>12}  " + "  ".join(f"{int(value):>6}" for value in row) for label, row in zip(LABELS, cm))
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="directory containing data1 and data2")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=20260819)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--pca-components", type=int, default=12)
    args = parser.parse_args()
    cases = load_cases(args.data_root)
    predictions, metadata = run_oof(cases, args.seed, args.n_splits, args.pca_components)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({
        "case_id": [case["case_id"] for case in cases],
        "diagnosis_root_cause": predictions,
        "true_label": [case["true_label"] for case in cases],
    })
    if frame["case_id"].duplicated().any() or set(frame["diagnosis_root_cause"]) - set(LABELS):
        raise AssertionError("invalid final result frame")
    csv_path = args.output_dir / "pca_kmeans_results.csv"
    score_path = args.output_dir / "scores.txt"
    metadata_path = args.output_dir / "experiment_metadata.json"
    frame.to_csv(csv_path, index=False)
    score_path.write_text(score_frame(frame), encoding="utf-8")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"PCA-KMeans complete: {len(frame)} cases, {metadata['n_splits']} OOF folds")
    print(score_path.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
