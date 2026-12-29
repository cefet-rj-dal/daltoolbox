# Changelog

## daltoolbox 1.5.757

CRAN release: 2026-12-16

### New Features

- **Missingness Indicator
  ([`imputation_indicator()`](https://cefet-rj-dal.github.io/daltoolbox/reference/imputation_indicator.md)):**
  added binary integer (`0`/`1`) missing-value indicator transform
  ([`fit()`](https://cefet-rj-dal.github.io/daltoolbox/reference/fit.md)
  /
  [`transform()`](https://cefet-rj-dal.github.io/daltoolbox/reference/transform.md))
  supporting `features = "missing-only"` or `"all"`, explicit `cols`,
  and custom `suffix`, preserving missingness signal without test-set
  leakage.
- **Density-Based Clustering
  ([`cluster_hdbscan()`](https://cefet-rj-dal.github.io/daltoolbox/reference/cluster_hdbscan.md),
  [`cluster_optics()`](https://cefet-rj-dal.github.io/daltoolbox/reference/cluster_optics.md)):**
  - Added `cluster_hdbscan(minPts = 5)` wrapping
    [`dbscan::hdbscan()`](https://michael.hahsler.net/dbscan/reference/hdbscan.html)
    with `noise_points` internal metric and external evaluation
    (`entropy`, `purity`, `adjusted_rand_index`).
  - Added `cluster_optics(minPts = 5, xi = 0.05, eps = NULL)` wrapping
    [`dbscan::optics()`](https://michael.hahsler.net/dbscan/reference/optics.html)
    and `dbscan::extractXi(..., minimum = TRUE)` with consecutive
    leaf-cluster numbering (`1..k`, noise = `0`).

### Dependencies & Documentation

- Updated `Imports` in `DESCRIPTION` to require `dbscan (>= 1.3.0)` for
  exact Xi extraction parity with `pydaltoolbox`.
- Added executable examples (`notebooks/` → `examples/`) and roxygen2
  documentation (`.Rd`) with full scientific references for
  `imputation_indicator`, `cluster_hdbscan`, and `cluster_optics`.
