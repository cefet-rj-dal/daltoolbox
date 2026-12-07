# Clustering utilities

Utility object that groups clustering metrics and model-selection
helpers.

## Usage

``` r
cluutils()
```

## Value

returns a `cluutils` object exposing metric and selector helpers.

## Details

The object organizes helpers into two semantic groups:

**Metrics**

- `metric_wcss()` computes the total within-cluster sum of squares.

- `metric_silhouette()` computes the mean silhouette score from pairwise
  distances.

- `metric_entropy()` computes external clustering entropy against a
  reference label.

- `metric_purity()` computes cluster purity against a reference label.

- `metric_davies_bouldin()` computes the Davies-Bouldin index.

- `metric_calinski_harabasz()` computes the Calinski-Harabasz score.

- `metric_adjusted_rand_index()` computes the adjusted Rand index.

- `metric_noise_points()` summarizes the number of noise points in
  density-based clustering.

- `metric_loglik()` and `metric_modularity()` expose model-specific
  quality summaries.

**Selectors**

- `selector_best()` selects the best hyperparameter value by direct
  optimization.

- `selector_elbow()` selects the elbow of a metric curve via maximum
  curvature.

Metric helpers return a standardized list with fields `metric`, `value`,
`goal`, and `type`. This keeps the contract uniform even when the
metrics themselves differ.

## Examples

``` r
utils <- cluutils()

data(iris)
x <- iris[, 1:4]
clu <- stats::kmeans(x, centers = 3)$cluster

utils$metric_wcss(x, clu)
#> $metric
#> [1] "wcss"
#> 
#> $value
#> [1] 3924.729
#> 
#> $goal
#> [1] "minimize"
#> 
#> $type
#> [1] "internal"
#> 
utils$metric_silhouette(x, clu)
#> $metric
#> [1] "silhouette"
#> 
#> $value
#> [1] 0.552819
#> 
#> $goal
#> [1] "maximize"
#> 
#> $type
#> [1] "internal"
#> 
utils$metric_entropy(clu, iris$Species)
#> $metric
#> [1] "entropy"
#> 
#> $value
#> [1] 0.3938863
#> 
#> $goal
#> [1] "minimize"
#> 
#> $type
#> [1] "external"
#> 
#> $details
#> # A tibble: 3 × 4
#>   x        ce   qtd    ceg
#>   <fct> <dbl> <int>  <dbl>
#> 1 1     0.771    62 0.319 
#> 2 2     0        50 0     
#> 3 3     0.297    38 0.0754
#> 
utils$selector_best(c(0.31, 0.42, 0.39), goal = "maximize")
#> [1] 2
```
