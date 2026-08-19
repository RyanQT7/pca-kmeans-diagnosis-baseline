#!/usr/bin/env python3
"""Nested-selection v2 of the leakage-safe initialized PCA/K-Means baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from pca_kmeans_baseline import LABELS, SIDES, SERIES, SCALARS, STATUS_FIELDS, _label_mapping, _path_values, _stats, extract_features, load_cases, score_frame


def extract_features_v2(data: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    base, names = extract_features(data)
    values = base.tolist()
    feature_names = list(names)
    lookup = dict(zip(names, base))
    pairs = (("l1", "l2"), ("l3", "l4"), ("l1", "l3"), ("l2", "l4"))
    for metric in SERIES[:-1] + SCALARS + STATUS_FIELDS:
        for left, right in pairs:
            for stat in ("mean", "std", "slope", "delta", "range"):
                a = lookup.get(f"{metric}.{left}.{stat}", np.nan)
                b = lookup.get(f"{metric}.{right}.{stat}", np.nan)
                values.extend([a - b, abs(a - b)])
                feature_names.extend([f"rel.{metric}.{left}-{right}.{stat}", f"absrel.{metric}.{left}-{right}.{stat}"])
    for left, right in (("l1-l2", "l2-l1"), ("l3-l4", "l4-l3")):
        for stat in ("mean", "std", "slope", "delta", "range"):
            a = lookup.get(f"transmission.{left}.{stat}", np.nan)
            b = lookup.get(f"transmission.{right}.{stat}", np.nan)
            values.extend([a - b, abs(a - b)])
            feature_names.extend([f"rel.transmission.{left}-{right}.{stat}", f"absrel.transmission.{left}-{right}.{stat}"])
    for metric in SERIES:
        keys = SIDES if metric != "transmission" else ("l1-l2", "l2-l1", "l3-l4", "l4-l3")
        for key in keys:
            raw = _path_values(data, metric, key)
            if len(raw) >= 2:
                cut = max(1, len(raw) // 3)
                early, late = raw[:cut], raw[-cut:]
                front_back = float(np.mean(late) - np.mean(early))
                late_volatility = float(np.std(late))
            else:
                front_back = 0.0 if raw else np.nan
                late_volatility = 0.0 if raw else np.nan
            values.extend([front_back, late_volatility])
            feature_names.extend([f"window.{metric}.{key}.front_back", f"window.{metric}.{key}.late_std"])
    return np.asarray(values, dtype=float), feature_names


def _fit_predict(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, components: int, seed: int) -> tuple[np.ndarray, dict[str, Any]]:
    imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    scaler = StandardScaler()
    train_i = imputer.fit_transform(train_x)
    test_i = imputer.transform(test_x)
    train_s = scaler.fit_transform(train_i)
    test_s = scaler.transform(test_i)
    keep = np.nanstd(train_s, axis=0) > 1e-12
    if not np.any(keep):
        raise ValueError("no nonconstant training feature")
    train_s, test_s = train_s[:, keep], test_s[:, keep]
    n_components = min(components, train_s.shape[0] - 1, train_s.shape[1])
    pca = PCA(n_components=n_components, svd_solver="full", random_state=seed)
    train_z = pca.fit_transform(train_s)
    test_z = pca.transform(test_s)
    refs = np.vstack([np.mean(train_z[train_y == label], axis=0) for label in LABELS])
    mapping, km = _label_mapping(train_z, train_y, refs)
    prediction = np.asarray([mapping[int(cluster)] for cluster in km.predict(test_z)], dtype=object)
    return prediction, {"components": int(n_components), "kept_features": int(np.sum(keep)), "explained_variance": float(np.sum(pca.explained_variance_ratio_)), "cluster_to_label": {str(k): v for k, v in sorted(mapping.items())}}


def run_oof_v2(cases: list[dict[str, Any]], seed: int, requested_splits: int) -> tuple[list[str], dict[str, Any]]:
    matrix, feature_names = [], []
    for case in cases:
        vector, names = extract_features_v2(case["data"])
        if feature_names and names != feature_names:
            raise AssertionError("feature schema changed")
        feature_names = names
        matrix.append(vector)
    x = np.vstack(matrix)
    y = np.asarray([case["true_label"] for case in cases], dtype=object)
    counts = {label: int(np.sum(y == label)) for label in LABELS}
    n_splits = min(requested_splits, min(counts.values()))
    outer = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    predictions = np.empty(len(cases), dtype=object)
    fold_info = []
    candidates = (3, 6, 12, 24)
    for fold, (train_idx, test_idx) in enumerate(outer.split(x, y), start=1):
        train_y = y[train_idx]
        inner_splits = min(3, min(int(np.sum(train_y == label)) for label in LABELS))
        inner = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed + fold)
        candidate_scores: dict[int, float] = {}
        for components in candidates:
            inner_pred = np.empty(len(train_idx), dtype=object)
            for inner_train, inner_valid in inner.split(x[train_idx], train_y):
                pred, _ = _fit_predict(x[train_idx][inner_train], train_y[inner_train], x[train_idx][inner_valid], components, seed)
                inner_pred[inner_valid] = pred
            candidate_scores[components] = float(f1_score(train_y, inner_pred, labels=list(LABELS), average="macro", zero_division=0))
        selected = max(candidates, key=lambda item: (candidate_scores[item], -item))
        pred, fit_info = _fit_predict(x[train_idx], train_y, x[test_idx], selected, seed)
        predictions[test_idx] = pred
        fold_info.append({"fold": fold, "train_cases": int(len(train_idx)), "test_cases": int(len(test_idx)), "selected_components": selected, "inner_macro_f1": {str(k): v for k, v in candidate_scores.items()}, **fit_info})
    if any(item not in LABELS for item in predictions):
        raise AssertionError("invalid OOF prediction")
    return predictions.tolist(), {"version": "v2", "n_cases": len(cases), "label_counts": counts, "n_splits": n_splits, "seed": seed, "feature_count": len(feature_names), "feature_names": feature_names, "folds": fold_info}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/v2"))
    parser.add_argument("--seed", type=int, default=20260819)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    cases = load_cases(args.data_root)
    predictions, metadata = run_oof_v2(cases, args.seed, args.folds)
    frame = pd.DataFrame({"case_id": [c["case_id"] for c in cases], "diagnosis_root_cause": predictions, "true_label": [c["true_label"] for c in cases]})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "pca_kmeans_results.csv", index=False)
    (args.output_dir / "scores.txt").write_text(score_frame(frame), encoding="utf-8")
    (args.output_dir / "experiment_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print((args.output_dir / "scores.txt").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
