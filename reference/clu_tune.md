# Clustering tuning (intrinsic metric)

Tune clustering hyperparameters by evaluating an intrinsic metric over a
parameter grid and selecting the elbow (max curvature).

## Usage

``` r
clu_tune(base_model, folds = 10, ranges = NULL)
```

## Arguments

- base_model:

  base model for tuning

- folds:

  number of folds for cross-validation

- ranges:

  a list of hyperparameter ranges to explore

## Value

returns a `clu_tune` object.

## References

Satopaa, V. et al. (2011). Finding a “Kneedle” in a Haystack.

## Examples

``` r
data(iris)

# fit model
model <- clu_tune(cluster_kmeans(k = 2), ranges = list(k = 2:10))

model <- fit(model, iris[,1:4])
model$k
#> [1] 2
```
