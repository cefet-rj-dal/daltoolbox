# Bagging (ipred)

Bagging classifier using
[`ipred::bagging`](https://rdrr.io/pkg/ipred/man/bagging.html).

## Usage

``` r
cla_bagging(attribute, nbagg = 25)
```

## Arguments

- attribute:

  target attribute name

- nbagg:

  number of bootstrap aggregations

## Value

returns a `cla_bagging` object

## References

Breiman, L. (1996). Bagging predictors. Machine Learning, 24(2):123-140.

## Examples

``` r
if (requireNamespace("ipred", quietly = TRUE)) {
 data(iris)
 model <- cla_bagging("Species", nbagg = 25)
 model <- fit(model, iris)
 pred <- predict(model, iris)
 eval <- evaluate(model, adjust_class_label(iris$Species), pred)
 eval$metrics
}
#>   accuracy TP  TN FP FN precision recall sensitivity specificity f1
#> 1        1 50 100  0  0         1      1           1           1  1
```
