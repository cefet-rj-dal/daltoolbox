# OPTICS

Ordering Points To Identify the Clustering Structure using
[`dbscan::optics`](https://michael.hahsler.net/dbscan/reference/optics.html)
and
[`dbscan::extractXi`](https://michael.hahsler.net/dbscan/reference/optics.html).

## Usage

``` r
cluster_optics(minPts = 5, xi = 0.05, eps = NULL)
```

## Arguments

- minPts:

  minimum number of points in a neighborhood (integer \>= 2)

- xi:

  steepness threshold for Xi cluster extraction, in (0, 1)

- eps:

  optional upper limit on neighborhood radius (default `NULL` =
  unrestricted)

## Value

returns a `cluster_optics` object

## Details

OPTICS generalizes DBSCAN by ordering observations according to their
reachability distances, capturing density-based cluster structure across
multiple scales. Leaf clusters are extracted using the Xi steepness
criterion (`extractXi(..., minimum = TRUE)`), labeling sparse
observations as noise (`0`) and numbering clusters consecutively `1..k`.

Default evaluation in `cluster_optics()` matches
[`cluster_dbscan()`](https://cefet-rj-dal.github.io/daltoolbox/reference/cluster_dbscan.md):

- main metric: `metric_noise_points()`

- internal evaluation: `noise_points`

- external evaluation: `entropy`, `purity`, `adjusted_rand_index`

## References

Ankerst, M., Breunig, M. M., Kriegel, H.-P., & Sander, J. (1999).
OPTICS: Ordering Points To Identify the Clustering Structure. SIGMOD
1999, 49-60.

Schubert, E., & Gertz, M. (2018). Improving the Cluster Structure
Extracted from OPTICS Plots. LWDA 2018, 318-329.

## Examples

``` r
model <- cluster_optics(minPts = 5, xi = 0.05)
data(iris)
model <- fit(model, iris[, 1:4])
clu <- cluster(model, iris[, 1:4])
table(clu)
#> clu
#>  0  1  2  3  4  5  6 
#> 87 14  7 15 10  5 12 
eval <- evaluate(model, clu, iris$Species)
eval
#> $clusters_entropy
#> # A tibble: 7 × 4
#>   x        ce   qtd    ceg
#>   <fct> <dbl> <int>  <dbl>
#> 1 0     1.56     87 0.907 
#> 2 1     0        14 0     
#> 3 2     0         7 0     
#> 4 3     0        15 0     
#> 5 4     0        10 0     
#> 6 5     0         5 0     
#> 7 6     0.650    12 0.0520
#> 
#> $clustering_entropy
#> [1] 0.9592538
#> 
#> $data_entropy
#> [1] 1.584963
#> 
#> $metrics
#>                metric       value     goal     type
#> 1        noise_points 87.00000000 minimize internal
#> 2             entropy  0.95925383 minimize external
#> 3              purity  0.64000000 maximize external
#> 4 adjusted_rand_index  0.09093917 maximize external
#> 
```
