# CART (rpart)

Classification tree using
[`rpart::rpart`](https://rdrr.io/pkg/rpart/man/rpart.html).

## Usage

``` r
cla_rpart(attribute)
```

## Arguments

- attribute:

  target attribute name

## Value

returns a `cla_rpart` object

## References

Breiman, L., Friedman, J., Olshen, R. and Stone, C. (1984).
Classification and Regression Trees. Wadsworth. Therneau, T. M. and
Atkinson, E. J. (1997). An Introduction to Recursive Partitioning Using
the rpart Routines.

## Examples

``` r
if (requireNamespace("rpart", quietly = TRUE)) {
 data(iris)
 model <- cla_rpart("Species")
 model <- fit(model, iris)
 pred <- predict(model, iris)
 eval <- evaluate(model, adjust_class_label(iris$Species), pred)
 eval$metrics
}
#>   accuracy TP  TN FP FN precision recall sensitivity specificity f1
#> 1     0.96 50 100  0  0         1      1           1           1  1
```
