# PAM (Partitioning Around Medoids)

Clustering around representative data points (medoids) with PAM.

## Usage

``` r
cluster_pam(k = 1)
```

## Arguments

- k:

  the number of clusters to generate.

## Value

returns PAM object.

## Details

More robust to outliers than k‑means. The intrinsic metric reported is
the within‑cluster SSE to medoids.

PAM proceeds in two phases: BUILD, a greedy selection of the initial
medoids, and SWAP, which exchanges a medoid with a non-medoid whenever
that lowers the total distance to the nearest medoid. The SWAP phase
uses the FastPAM1 scheme (Schubert & Rousseeuw, 2019), which evaluates
the cost change of every candidate swap in a single pass and therefore
reaches the same local optimum as classic PAM (identical medoids) while
being markedly faster as the number of clusters grows (e.g. about 20x at
k = 20 in the reference port). Inspired by the classic PAM and evolved
with the FastPAM1 scheme (see references).

The base
[`clusterer()`](https://cefet-rj-dal.github.io/daltoolbox/reference/clusterer.md)
uses `wcss` as a generic default, but `cluster_pam()` specializes that
choice because PAM is commonly compared through partition quality
indices that balance cohesion and separation.

Default evaluation in `cluster_pam()` is:

- main metric: `metric_silhouette()`

- internal evaluation: `silhouette`, `davies_bouldin`,
  `calinski_harabasz`

- external evaluation: `entropy`, `purity`, `adjusted_rand_index`

The generic `wcss` fallback is not used as the main metric because PAM
is not optimized around centroids and is usually interpreted through
medoid-based partition quality rather than only through within-cluster
dispersion.

## References

Kaufman, L. and Rousseeuw, P. J. (1990). Finding Groups in Data: An
Introduction to Cluster Analysis. Schubert, E. and Rousseeuw, P. J.
(2019). Faster k-Medoids Clustering: Improving the PAM, CLARA, and
CLARANS Algorithms. In Similarity Search and Applications (SISAP 2019),
171-187. Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the
interpretation and validation of cluster analysis. Davies, D. L., &
Bouldin, D. W. (1979). A cluster separation measure. Calinski, T., &
Harabasz, J. (1974). A dendrite method for cluster analysis.

## Examples

``` r
# setup clustering
model <- cluster_pam(k = 3)

#load dataset
data(iris)

# build model
model <- fit(model, iris[,1:4])
clu <- cluster(model, iris[,1:4])
table(clu)
#> clu
#>  1  2  3 
#> 50 62 38 

# evaluate model using external metric
eval <- evaluate(model, clu, iris$Species)
eval
#> $clusters_entropy
#> # A tibble: 3 × 4
#>   x        ce   qtd    ceg
#>   <fct> <dbl> <int>  <dbl>
#> 1 1     0        50 0     
#> 2 2     0.771    62 0.319 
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
