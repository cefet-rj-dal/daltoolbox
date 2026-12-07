# DBSCAN

Density-Based Spatial Clustering of Applications with Noise using
[`dbscan::dbscan`](https://michael.hahsler.net/dbscan/reference/dbscan.html).

## Usage

``` r
cluster_dbscan(minPts = 3, eps = NULL)
```

## Arguments

- minPts:

  minimum number of points

- eps:

  distance value

## Value

returns a dbscan object

## Details

Discovers clusters as dense regions separated by sparse areas.
Hyperparameters are `eps` (neighborhood radius) and `minPts` (minimum
points). If `eps` is missing, it is estimated from the kNN distance
curve elbow.

The base
[`clusterer()`](https://cefet-rj-dal.github.io/daltoolbox/reference/clusterer.md)
uses `wcss` as a generic default, but `cluster_dbscan()` specializes
that choice because DBSCAN does not force a centroid-based partition and
can label observations as noise.

Default evaluation in `cluster_dbscan()` is:

- main metric: `metric_noise_points()`

- internal evaluation: `noise_points`

- external evaluation: `entropy`, `purity`, `adjusted_rand_index`

The general `wcss` fallback is not used as the main metric because it
ignores the central modeling choice of DBSCAN: distinguishing dense
clusters from sparse or noisy observations.

## References

Ester, M., Kriegel, H.-P., Sander, J., Xu, X. (1996). A Density-Based
Algorithm for Discovering Clusters in Large Spatial Databases with
Noise. Zhao, Y., & Karypis, G. (2001). Criterion functions for document
clustering.

## Examples

``` r
# setup clustering
model <- cluster_dbscan(minPts = 3)

#load dataset
data(iris)

# build model
model <- fit(model, iris[,1:4])
clu <- cluster(model, iris[,1:4])
table(clu)
#> clu
#>  0  1  2  3  4 
#> 26 47 38  4 35 

# evaluate model using external metric
eval <- evaluate(model, clu, iris$Species)
eval
#> $clusters_entropy
#> # A tibble: 5 × 4
#>   x        ce   qtd    ceg
#>   <fct> <dbl> <int>  <dbl>
#> 1 0     1.18     26 0.205 
#> 2 1     0        47 0     
#> 3 2     0        38 0     
#> 4 3     0         4 0     
#> 5 4     0.422    35 0.0985
#> 
#> $clustering_entropy
#> [1] 0.3037218
#> 
#> $data_entropy
#> [1] 1.584963
#> 
#> $metrics
#>                metric      value     goal     type
#> 1        noise_points 26.0000000 minimize internal
#> 2             entropy  0.3037218 minimize external
#> 3              purity  0.9266667 maximize external
#> 4 adjusted_rand_index  0.6795278 maximize external
#> 
```
