# k-means

k-means clustering using
[`stats::kmeans`](https://rdrr.io/r/stats/kmeans.html).

## Usage

``` r
cluster_kmeans(k = 1, nstart = 10)
```

## Arguments

- k:

  the number of clusters to form.

- nstart:

  number of random initializations; the best (lowest within-cluster sum
  of squares) is kept. Default 10 for robust clustering (stats::kmeans
  uses 1).

## Value

returns a k-means object.

## Details

Partitions data into k clusters minimizing within‑cluster sum of
squares. The intrinsic quality metric returned is the total
within‑cluster SSE (lower is better).

The base
[`clusterer()`](https://cefet-rj-dal.github.io/daltoolbox/reference/clusterer.md)
uses `wcss` as a generic default, but `cluster_kmeans()` specializes
that choice because k-means is usually interpreted through compactness
and separation between centroid-based groups.

Default evaluation in `cluster_kmeans()` is:

- main metric: `metric_silhouette()`

- internal evaluation: `silhouette`, `davies_bouldin`,
  `calinski_harabasz`

- external evaluation: `entropy`, `purity`, `adjusted_rand_index`

The general `wcss` fallback is not kept as the main metric here because
it decreases mechanically as `k` grows and is therefore weaker as a
standalone quality criterion for comparing partitions.

## References

MacQueen, J. (1967). Some Methods for classification and Analysis of
Multivariate Observations. Lloyd, S. (1982). Least squares quantization
in PCM. Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the
interpretation and validation of cluster analysis. Davies, D. L., &
Bouldin, D. W. (1979). A cluster separation measure. Calinski, T., &
Harabasz, J. (1974). A dendrite method for cluster analysis.

## Examples

``` r
# setup clustering
model <- cluster_kmeans(k=3)

#load dataset
data(iris)

# build model
model <- fit(model, iris[,1:4])
clu <- cluster(model, iris[,1:4])
table(clu)
#> clu
#>  1  2  3 
#> 62 50 38 

# evaluate model using external metric
eval <- evaluate(model, clu, iris$Species)
eval
#> $clusters_entropy
#> # A tibble: 3 × 4
#>   x        ce   qtd    ceg
#>   <fct> <dbl> <int>  <dbl>
#> 1 1     0.771    62 0.319 
#> 2 2     0        50 0     
#> 3 3     0.297    38 0.0754
#> 
#> $clustering_entropy
#> [1] 0.3938863
#> 
#> $data_entropy
#> [1] 1.584963
#> 
#> $metrics
#>                metric      value     goal     type
#> 1          silhouette  0.5528190 maximize internal
#> 2      davies_bouldin  0.6619715 minimize internal
#> 3   calinski_harabasz 11.2836215 maximize internal
#> 4             entropy  0.3938863 minimize external
#> 5              purity  0.8933333 maximize external
#> 6 adjusted_rand_index  0.7302383 maximize external
#> 
```
