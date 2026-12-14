# HDBSCAN

Hierarchical Density-Based Spatial Clustering of Applications with Noise
using
[`dbscan::hdbscan`](https://michael.hahsler.net/dbscan/reference/hdbscan.html).

## Usage

``` r
cluster_hdbscan(minPts = 5)
```

## Arguments

- minPts:

  minimum cluster size / core distance neighborhood (integer \>= 2)

## Value

returns a `cluster_hdbscan` object

## Details

HDBSCAN extends DBSCAN by converting it into a hierarchical clustering
algorithm and extracting flat clusters based on excess-of-mass stability
across varying density levels. Unlike DBSCAN, it does not require a
fixed `eps` radius and is controlled primarily by `minPts`. Observations
in sparse regions are labeled as noise (`0`).

Default evaluation in `cluster_hdbscan()` matches
[`cluster_dbscan()`](https://cefet-rj-dal.github.io/daltoolbox/reference/cluster_dbscan.md):

- main metric: `metric_noise_points()`

- internal evaluation: `noise_points`

- external evaluation: `entropy`, `purity`, `adjusted_rand_index`

## References

Campello, R. J. G. B., Moulavi, D., & Sander, J. (2013). Density-Based
Clustering Based on Hierarchical Density Estimates. PAKDD 2013, 160-172.

Zhao, Y., & Karypis, G. (2001). Criterion functions for document
clustering.

## Examples

``` r
model <- cluster_hdbscan(minPts = 5)
data(iris)
model <- fit(model, iris[, 1:4])
clu <- cluster(model, iris[, 1:4])
table(clu)
#> clu
#>   1   2 
#> 100  50 
eval <- evaluate(model, clu, iris$Species)
eval
#> $clusters_entropy
#> # A tibble: 2 × 4
#>   x        ce   qtd   ceg
#>   <fct> <dbl> <int> <dbl>
#> 1 1         1   100 0.667
#> 2 2         0    50 0    
#> 
#> $clustering_entropy
#> [1] 0.6666667
#> 
#> $data_entropy
#> [1] 1.584963
#> 
#> $metrics
#>                metric     value     goal     type
#> 1        noise_points 0.0000000 minimize internal
#> 2             entropy 0.6666667 minimize external
#> 3              purity 0.6666667 maximize external
#> 4 adjusted_rand_index 0.5681159 maximize external
#> 
```
