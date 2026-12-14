# daltoolbox 1.5.747

## New Features

- **Missingness Indicator (`imputation_indicator()`):** added binary integer (`0`/`1`) missing-value indicator transform (`fit()` / `transform()`) supporting `features = "missing-only"` or `"all"`, explicit `cols`, and custom `suffix`, preserving missingness signal without test-set leakage.
- **Density-Based Clustering (`cluster_hdbscan()`, `cluster_optics()`):**
  - Added `cluster_hdbscan(minPts = 5)` wrapping `dbscan::hdbscan()` with `noise_points` internal metric and external evaluation (`entropy`, `purity`, `adjusted_rand_index`).
  - Added `cluster_optics(minPts = 5, xi = 0.05, eps = NULL)` wrapping `dbscan::optics()` and `dbscan::extractXi(..., minimum = TRUE)` with consecutive leaf-cluster numbering (`1..k`, noise = `0`).

## Dependencies & Documentation

- Updated `Imports` in `DESCRIPTION` to require `dbscan (>= 1.3.0)` for exact Xi extraction parity with `pydaltoolbox`.
- Added executable examples (`notebooks/` → `examples/`) and roxygen2 documentation (`.Rd`) with full scientific references for `imputation_indicator`, `cluster_hdbscan`, and `cluster_optics`.
