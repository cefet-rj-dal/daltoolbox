## Release summary (daltoolbox 1.5.747)

This is a minor feature release adding three new methods aligned with `pydaltoolbox 1.5.757`:

- `imputation_indicator()`: binary missing-value indicator transform (`fit()` / `transform()`).
- `cluster_hdbscan()`: hierarchical density-based clustering via `dbscan::hdbscan()`.
- `cluster_optics()`: reachability ordering and Xi leaf-cluster extraction via `dbscan::optics()` and `dbscan::extractXi(..., minimum = TRUE)`.
- Updated `DESCRIPTION` to require `dbscan (>= 1.3.0)`.

## Test environments

- Windows (local), R 4.5.0

## R CMD check results

- Please run `R CMD check --as-cran` before submission and record final `0 errors | 0 warnings | 0 notes` here.
