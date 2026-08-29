# PCA + Initialized K-Means Native-Endpoint Baseline

This baseline performs case-level feature extraction, scaling, PCA,
known-state initialized K-Means, and cluster matching while preserving each
case's native endpoint identifiers. The formal evaluation uses a fixed
alarm-time split: `alarm_time < 2025-10-01 00:00:00` is Train/Development and
the cutoff itself and later cases are Test.

Endpoints are discovered dynamically from `link_side_ip_interface_map.keys()`.
Telemetry features retain those exact names, and transmission retains native
directions such as `l1-l2` or `l4-l3`. No endpoint is renamed according to the
alarm location or interface rate.

Cases are partitioned into native endpoint cohorts. In formal time-split mode,
each cohort is fit once on Train/Development and applied to Test. The imputer,
scaler, PCA, training-class reference centers, initialized K-Means, and cluster
mapping are all fit on Train/Development only. The historical OOF mode remains
available for reproducibility; it fits the same objects inside each fold.
K-Means uses training class means in PCA space as initialization with `n_init=1`.

## Run

```bash
python3 time_split.py \
  --data-root /path/to/data \
  --output-dir /path/to/results/time_split_20251001

python3 run_experiment.py \
  --data-root /path/to/data \
  --split-dir /path/to/results/time_split_20251001 \
  --output-dir /path/to/results/pca-kmeans/time_split_20251001
```

The time-split run writes `pca_kmeans_test_results.csv`, `scores.txt`, and compact
fit metadata; the result CSV contains Test cases only. JSON `label` is the sole
ground truth source and is removed before feature extraction. `time_split.py`
supports the observed timestamp spellings without converting time zones and
fails if a timestamp is missing or unsupported.

Generated data, predictions, scores, logs, caches, and model weights are local
artifacts and are not committed.
