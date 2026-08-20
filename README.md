# PCA + Initialized K-Means Native-Endpoint Baseline

This baseline performs case-level feature extraction, scaling, PCA,
known-state initialized K-Means, and cluster matching while preserving each
case's native endpoint identifiers.

Endpoints are discovered dynamically from `link_side_ip_interface_map.keys()`.
Telemetry features retain those exact names, and transmission retains native
directions such as `l1-l2` or `l4-l3`. No endpoint is renamed according to the
alarm location or interface rate.

Cases are partitioned into native endpoint cohorts. Within each cohort, every
case receives exactly one stratified out-of-fold prediction from its endpoints
plus `fiber`. Each fold fits the imputer, scaler, PCA, training-class reference
centers, initialized K-Means, and cluster mapping on training cases only. Test
cases are transformed and predicted only. K-Means uses training class means in
PCA space as initialization with `n_init=1`.

## Run

```bash
python3 run_experiment.py \
  --data-root /path/to/data \
  --output-dir /path/to/results/pca-kmeans/native_endpoints
```

The run writes `pca_kmeans_results.csv`, `scores.txt`, and compact fold
metadata. JSON `label` is the sole ground truth source and is removed before
feature extraction.

Generated data, predictions, scores, logs, caches, and model weights are local
artifacts and are not committed.
