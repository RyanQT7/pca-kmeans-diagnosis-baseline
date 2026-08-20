# PCA + Initialized K-Means Diagnosis Baseline

This project implements case-level feature extraction followed by scaling,
PCA, known-state initialized K-Means, and cluster-to-label matching. The
official classes are `l1` (400G fault), `l2` (200G fault), and `fiber`.

Each JSON is one sample. Numeric telemetry inside a case is summarized with a
fixed feature schema; timestamps and lanes are never split into independent
samples.

## Run

Install `requirements.txt`, then run against a directory containing `data1/`
and `data2/`:

```bash
python3 run_experiment.py \
  --data-root /path/to/data \
  --output-dir /path/to/results/pca-kmeans/correct_labels
```

The run generates `pca_kmeans_results.csv`, `scores.txt`, and fold metadata.
Re-score a result with:

```bash
python3 score.py --predictions /path/to/pca_kmeans_results.csv \
  --output /path/to/scores.txt
```

## Method and leakage controls

The JSON `label` is the sole ground-truth source. A non-fiber endpoint label is
converted to the official `l1` or `l2` class from that endpoint's explicit
`400G`/`200G` value in `link_side_ip_interface_map`. The label field is removed
before feature extraction and is never a feature.

The experiment produces one out-of-fold prediction per case using up to five
stratified folds. In every fold, missing-value handling, scaling, PCA, the
three class-reference centers, initialized K-Means, and cluster-to-label
matching are fit on training cases only. Test cases are transformed and
predicted only; test labels never participate in fitting or mapping. K-Means
uses the three training-class means in PCA space as initialization with
`n_init=1`, and its cluster mapping is derived from training assignments only.

This is an adaptation of the paper's core PCA/MLaaS localization idea, not a
reproduction of its original data or claimed accuracy. Generated data,
predictions, scores, metadata, logs, caches, and model weights are intentionally
ignored and are not committed.
