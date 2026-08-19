# PCA-KMeans Diagnosis Baseline

This is a case-level `PCA -> known-state initialized K-Means` baseline for the
three diagnoses `remote`, `local`, and `fiber`. It adapts the core idea of
the optical-network soft-failure localization method to the supplied JSON
cases. Each JSON file is one sample; timestamps/lanes inside one case are
summarized and are never split across train and test.

## Run

The data argument is the directory containing `data1/` and `data2/`:

```bash
python3 run_experiment.py --data-root /path/to/data
```

The actual experiment used a fixed seed and up to five stratified folds. The
default run writes:

* `outputs/pca_kmeans_results.csv`
* `outputs/scores.txt`
* `outputs/experiment_metadata.json`

Re-score an existing CSV with:

```bash
python3 score.py --predictions outputs/pca_kmeans_results.csv \
  --output outputs/scores.txt
```

Install the numerical dependencies from `requirements.txt` in an environment
that has access to the supplied data. No model weights are required.

## Implementation and leakage controls

`src/pca_kmeans_baseline.py` extracts a fixed-length case vector from numeric
telemetry: robust summary statistics, temporal slope/delta, lane-side values,
link directions, and numeric encodings of status fields. The explicit JSON
`label`, directory name, case id, and other answer-bearing metadata are not
features. Missing values are represented as NaN and handled by a
training-fold median imputer with missingness indicators, followed by
training-fold standardization.

For every stratified fold, the imputer, scaler, PCA, three training-state
reference centroids, initialized K-Means, and cluster-to-label assignment are
fit using the training cases only. The test cases are only transformed and
predicted. Reference centroids are the three training-class means in PCA
space; K-Means uses them as `init`, `n_init=1`. The cluster mapping is a
training-only Hungarian assignment. The result is an OOF prediction for every
case exactly once.

This is a current-dataset baseline implementation, not a reproduction of the
paper's original data, labels, deployment service, or reported accuracy.
