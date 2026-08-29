#!/usr/bin/env python3
"""Leakage-safe PCA + initialized K-Means using case-native endpoints."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SERIES = ("bias", "rxpower", "txpower", "media_snr", "host_snr", "serdes_snr")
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
    array = np.asarray(values, dtype=float)
    slope = float(np.polyfit(np.arange(len(array), dtype=float), array, 1)[0]) if len(array) > 1 else 0.0
    return [
        float(np.mean(array)), float(np.std(array)), float(np.min(array)), float(np.max(array)),
        float(np.median(array)), float(np.quantile(array, 0.25)), float(np.quantile(array, 0.75)),
        float(np.max(array) - np.min(array)), slope, float(array[-1] - array[0]), float(len(array)),
    ]


def endpoint_keys(data: dict[str, Any]) -> tuple[str, ...]:
    mapping = data.get("link_side_ip_interface_map")
    if not isinstance(mapping, dict) or len(mapping) < 2:
        raise ValueError("link_side_ip_interface_map must define at least two endpoints")
    endpoints = tuple(str(key) for key in mapping)
    if len(set(endpoints)) != len(endpoints):
        raise ValueError("duplicate endpoint identifier")
    return endpoints


def _append_stats(values: list[float], prefix: str, output: list[float], names: list[str]) -> None:
    for stat_name, value in zip(STAT_NAMES, _stats(values)):
        output.append(value)
        names.append(f"{prefix}.{stat_name}")


def extract_features(data: dict[str, Any], endpoints: tuple[str, ...]) -> tuple[np.ndarray, list[str]]:
    """Fixed features for one native-endpoint cohort; never reads the label."""
    values: list[float] = []
    names: list[str] = []
    for metric in SERIES:
        outer = data.get(metric)
        for endpoint in endpoints:
            raw = outer.get(endpoint) if isinstance(outer, dict) else None
            _append_stats(_numeric_leaves(raw), f"{metric}.{endpoint}", values, names)
    transmission = data.get("transmission")
    for source, target in itertools.permutations(endpoints, 2):
        direction = f"{source}-{target}"
        raw = transmission.get(direction) if isinstance(transmission, dict) else None
        _append_stats(_numeric_leaves(raw), f"transmission.{direction}", values, names)
    for metric in SCALARS:
        outer = data.get(metric)
        for endpoint in endpoints:
            raw = outer.get(endpoint) if isinstance(outer, dict) else None
            _append_stats(_numeric_leaves(raw), f"{metric}.{endpoint}", values, names)
    for metric in STATUS_FIELDS:
        outer = data.get(metric)
        for endpoint in endpoints:
            raw = outer.get(endpoint) if isinstance(outer, dict) else None
            items = raw.values() if isinstance(raw, dict) else [raw]
            parsed = [_status_number(item) for item in items]
            _append_stats([item for item in parsed if item is not None], f"{metric}.{endpoint}", values, names)
    return np.asarray(values, dtype=float), names


def load_cases(data_root: Path) -> list[dict[str, Any]]:
    roots = [data_root / "data1", data_root / "data2"]
    if not any(root.is_dir() for root in roots):
        roots = [data_root]
    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    for root in roots:
        for path in sorted(root.glob("*/*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(f"case is not an object: {path}")
            case_id = path.stem
            if case_id in seen:
                raise ValueError(f"duplicate case_id: {case_id}")
            endpoints = endpoint_keys(data)
            true_label = data.get("label")
            if true_label not in {*endpoints, "fiber"}:
                raise ValueError(f"JSON label outside native candidates for {case_id}: {true_label}")
            observable = {key: value for key, value in data.items() if key != "label"}
            cases.append({"case_id": case_id, "true_label": str(true_label), "endpoints": endpoints, "data": observable})
            seen.add(case_id)
    if not cases:
        raise ValueError(f"no labelled cases below {data_root}")
    return sorted(cases, key=lambda item: item["case_id"])


def _fit_mapping(train_z: np.ndarray, train_y: np.ndarray, labels: tuple[str, ...], centers: np.ndarray, seed: int) -> tuple[dict[int, str], KMeans]:
    model = KMeans(n_clusters=len(labels), init=centers, n_init=1, random_state=seed, max_iter=300, algorithm="lloyd")
    model.fit(train_z)
    counts = np.zeros((len(labels), len(labels)), dtype=int)
    for cluster, label in zip(model.labels_, train_y):
        counts[int(cluster), labels.index(str(label))] += 1
    rows, columns = linear_sum_assignment(-counts)
    mapping = {int(row): labels[int(column)] for row, column in zip(rows, columns)}
    if len(mapping) != len(labels):
        remaining = [label for label in labels if label not in mapping.values()]
        for cluster in range(len(labels)):
            mapping.setdefault(cluster, remaining.pop(0))
    return mapping, model


def _cohort_oof(cases: list[dict[str, Any]], indices: list[int], endpoints: tuple[str, ...], seed: int, requested_splits: int, pca_components: int) -> tuple[dict[int, str], dict[str, Any]]:
    labels = (*endpoints, "fiber")
    matrix: list[np.ndarray] = []
    feature_names: list[str] | None = None
    for index in indices:
        vector, names = extract_features(cases[index]["data"], endpoints)
        if feature_names is None:
            feature_names = names
        elif names != feature_names:
            raise AssertionError("feature schema changed inside endpoint cohort")
        matrix.append(vector)
    X = np.vstack(matrix)
    y = np.asarray([cases[index]["true_label"] for index in indices], dtype=object)
    counts = {label: int(np.sum(y == label)) for label in labels}
    n_splits = min(requested_splits, min(counts.values()))
    if n_splits < 2:
        raise ValueError(f"not enough samples for native cohort OOF {endpoints}: {counts}")
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    cohort_predictions = np.empty(len(indices), dtype=object)
    folds: list[dict[str, Any]] = []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y), start=1):
        imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(imputer.fit_transform(X[train_idx]))
        test_scaled = scaler.transform(imputer.transform(X[test_idx]))
        components = min(pca_components, train_scaled.shape[0] - 1, train_scaled.shape[1])
        pca = PCA(n_components=components, svd_solver="full", random_state=seed)
        train_z = pca.fit_transform(train_scaled)
        test_z = pca.transform(test_scaled)
        centers = np.vstack([np.mean(train_z[y[train_idx] == label], axis=0) for label in labels])
        mapping, model = _fit_mapping(train_z, y[train_idx], labels, centers, seed)
        cohort_predictions[test_idx] = [mapping[int(cluster)] for cluster in model.predict(test_z)]
        folds.append({
            "fold": fold, "train_cases": int(len(train_idx)), "test_cases": int(len(test_idx)),
            "pca_components": int(components),
            "train_reference_counts": {label: int(np.sum(y[train_idx] == label)) for label in labels},
            "cluster_to_label": {str(key): value for key, value in sorted(mapping.items())},
        })
    if any(prediction not in labels for prediction in cohort_predictions):
        raise AssertionError("invalid cohort OOF prediction")
    return {global_index: str(cohort_predictions[position]) for position, global_index in enumerate(indices)}, {
        "endpoints": list(endpoints), "candidate_labels": list(labels), "n_cases": len(indices),
        "label_counts": counts, "n_splits": n_splits, "feature_count": len(feature_names or []), "folds": folds,
    }


def run_oof(cases: list[dict[str, Any]], seed: int, requested_splits: int, pca_components: int) -> tuple[list[str], dict[str, Any]]:
    cohorts: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for index, case in enumerate(cases):
        cohorts[case["endpoints"]].append(index)
    predictions: dict[int, str] = {}
    cohort_metadata: list[dict[str, Any]] = []
    for endpoints, indices in sorted(cohorts.items()):
        current, metadata = _cohort_oof(cases, indices, endpoints, seed, requested_splits, pca_components)
        predictions.update(current)
        cohort_metadata.append(metadata)
    if len(predictions) != len(cases):
        raise AssertionError("not every case received exactly one OOF prediction")
    ordered = [predictions[index] for index in range(len(cases))]
    for prediction, case in zip(ordered, cases):
        if prediction not in {*case["endpoints"], "fiber"}:
            raise AssertionError("prediction outside case-native candidates")
    return ordered, {"n_cases": len(cases), "seed": seed, "cohorts": cohort_metadata}


def _time_cohort(
    cases: list[dict[str, Any]],
    train_indices: list[int],
    test_indices: list[int],
    endpoints: tuple[str, ...],
    seed: int,
    pca_components: int,
) -> tuple[dict[int, str], dict[str, Any]]:
    """Fit one native-endpoint cohort on the pre-cutoff cases only."""
    labels = (*endpoints, "fiber")
    if not train_indices:
        raise ValueError(f"no training cases for test cohort {endpoints}")
    if not test_indices:
        return {}, {"endpoints": list(endpoints), "candidate_labels": list(labels), "test_cases": 0}

    def matrix_for(indices: list[int]) -> tuple[np.ndarray, list[str]]:
        matrix: list[np.ndarray] = []
        feature_names: list[str] | None = None
        for index in indices:
            vector, names = extract_features(cases[index]["data"], endpoints)
            if feature_names is None:
                feature_names = names
            elif names != feature_names:
                raise AssertionError("feature schema changed inside endpoint cohort")
            matrix.append(vector)
        return np.vstack(matrix), feature_names or []

    train_x, feature_names = matrix_for(train_indices)
    test_x, test_feature_names = matrix_for(test_indices)
    if feature_names != test_feature_names:
        raise AssertionError("train/test feature schema changed inside endpoint cohort")
    train_y = np.asarray([cases[index]["true_label"] for index in train_indices], dtype=object)
    train_counts = {label: int(np.sum(train_y == label)) for label in labels}
    missing = [label for label, count in train_counts.items() if count == 0]
    if missing:
        raise ValueError(f"training split lacks reference class(es) {missing} for {endpoints}: {train_counts}")

    imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(imputer.fit_transform(train_x))
    test_scaled = scaler.transform(imputer.transform(test_x))
    components = min(pca_components, train_scaled.shape[0] - 1, train_scaled.shape[1])
    if components < 1:
        raise ValueError(f"training cohort too small for PCA: {endpoints}")
    pca = PCA(n_components=components, svd_solver="full", random_state=seed)
    train_z = pca.fit_transform(train_scaled)
    test_z = pca.transform(test_scaled)
    centers = np.vstack([np.mean(train_z[train_y == label], axis=0) for label in labels])
    mapping, model = _fit_mapping(train_z, train_y, labels, centers, seed)
    predictions = [mapping[int(cluster)] for cluster in model.predict(test_z)]
    if any(prediction not in labels for prediction in predictions):
        raise AssertionError("invalid time-split prediction")
    metadata = {
        "endpoints": list(endpoints),
        "candidate_labels": list(labels),
        "train_cases": len(train_indices),
        "test_cases": len(test_indices),
        "feature_count": len(feature_names),
        "pca_components": int(components),
        "train_reference_counts": train_counts,
        "cluster_to_label": {str(key): value for key, value in sorted(mapping.items())},
    }
    return dict(zip(test_indices, predictions)), metadata


def run_time_split(
    cases: list[dict[str, Any]],
    train_case_ids: set[str],
    test_case_ids: set[str],
    seed: int,
    pca_components: int,
) -> tuple[dict[int, str], dict[str, Any]]:
    """Train once on the pre-cutoff set and predict the post-cutoff set."""
    all_case_ids = {case["case_id"] for case in cases}
    if train_case_ids & test_case_ids:
        raise ValueError("time split train/test IDs overlap")
    if train_case_ids | test_case_ids != all_case_ids:
        raise ValueError("time split does not cover exactly the loaded cases")
    train_indices = [index for index, case in enumerate(cases) if case["case_id"] in train_case_ids]
    test_indices = [index for index, case in enumerate(cases) if case["case_id"] in test_case_ids]
    train_cohorts: dict[tuple[str, ...], list[int]] = defaultdict(list)
    test_cohorts: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for index in train_indices:
        train_cohorts[cases[index]["endpoints"]].append(index)
    for index in test_indices:
        test_cohorts[cases[index]["endpoints"]].append(index)

    predictions: dict[int, str] = {}
    cohort_metadata: list[dict[str, Any]] = []
    for endpoints, cohort_test_indices in sorted(test_cohorts.items()):
        current, metadata = _time_cohort(
            cases, train_cohorts.get(endpoints, []), cohort_test_indices,
            endpoints, seed, pca_components,
        )
        predictions.update(current)
        cohort_metadata.append(metadata)
    if len(predictions) != len(test_indices):
        raise AssertionError("not every time-split test case received one prediction")
    for index, prediction in predictions.items():
        if prediction not in {*cases[index]["endpoints"], "fiber"}:
            raise AssertionError("prediction outside case-native candidates")
    return predictions, {
        "split": "alarm_time",
        "train_cases": len(train_indices),
        "test_cases": len(test_indices),
        "seed": seed,
        "cohorts": cohort_metadata,
    }


def _score_labels(frame: pd.DataFrame) -> list[str]:
    return sorted((set(frame["true_label"]) | set(frame["diagnosis_root_cause"])) - {"fiber"}) + ["fiber"]


def score_frame(frame: pd.DataFrame) -> str:
    labels = _score_labels(frame)
    y_true = frame["true_label"].tolist(); y_pred = frame["diagnosis_root_cause"].tolist()
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(y_true, y_pred, labels=labels, target_names=labels, digits=6, zero_division=0)
    lines = [
        "PCA + initialized K-Means case-native endpoint scores",
        f"Accuracy: {accuracy_score(y_true, y_pred):.6f}",
        f"Macro Precision: {precision_score(y_true, y_pred, labels=labels, average='macro', zero_division=0):.6f}",
        f"Macro Recall: {recall_score(y_true, y_pred, labels=labels, average='macro', zero_division=0):.6f}",
        f"Macro F1: {f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0):.6f}",
        "", report.rstrip(), "", f"Confusion Matrix (rows=true, columns=predicted; order={','.join(labels)}):",
        "              " + "  ".join(f"{label:>6}" for label in labels),
    ]
    lines.extend(f"{label:>12}  " + "  ".join(f"{int(value):>6}" for value in row) for label, row in zip(labels, cm))
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=20260820)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--pca-components", type=int, default=12)
    parser.add_argument(
        "--split-dir", type=Path,
        help="Directory containing train_case_ids.json and test_case_ids.json for a fixed time split",
    )
    args = parser.parse_args()
    cases = load_cases(args.data_root)
    if args.split_dir:
        train_case_ids = set(json.loads((args.split_dir / "train_case_ids.json").read_text(encoding="utf-8")))
        test_case_ids = set(json.loads((args.split_dir / "test_case_ids.json").read_text(encoding="utf-8")))
        predictions_by_index, metadata = run_time_split(
            cases, train_case_ids, test_case_ids, args.seed, args.pca_components,
        )
        test_indices = [index for index, case in enumerate(cases) if case["case_id"] in test_case_ids]
        # Test labels are read only here, after all test predictions are fixed.
        frame = pd.DataFrame({
            "case_id": [cases[index]["case_id"] for index in test_indices],
            "diagnosis_root_cause": [predictions_by_index[index] for index in test_indices],
            "true_label": [cases[index]["true_label"] for index in test_indices],
        })
        score_text = f"Train cases: {len(train_case_ids)}\nTest cases: {len(test_case_ids)}\n\n{score_frame(frame)}"
    else:
        predictions, metadata = run_oof(cases, args.seed, args.n_splits, args.pca_components)
        frame = pd.DataFrame({
            "case_id": [case["case_id"] for case in cases],
            "diagnosis_root_cause": predictions,
            "true_label": [case["true_label"] for case in cases],
        })
        score_text = score_frame(frame)
    if frame["case_id"].duplicated().any():
        raise AssertionError("duplicate final case_id")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_name = "pca_kmeans_test_results.csv" if args.split_dir else "pca_kmeans_results.csv"
    frame.to_csv(args.output_dir / results_name, index=False)
    (args.output_dir / "scores.txt").write_text(score_text, encoding="utf-8")
    (args.output_dir / "experiment_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print((args.output_dir / "scores.txt").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
