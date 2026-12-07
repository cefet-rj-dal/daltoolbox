# Boosting (adabag)

Boosting classifier using
[`adabag::boosting`](https://rdrr.io/pkg/adabag/man/boosting.html).

## Usage

``` r
cla_boosting(attribute, mfinal = 50)
```

## Arguments

- attribute:

  target attribute name

- mfinal:

  number of boosting iterations

## Value

returns a `cla_boosting` object

## References

Freund, Y. and Schapire, R. E. (1997). A Decision-Theoretic
Generalization of On-Line Learning and an Application to Boosting.
Journal of Computer and System Sciences, 55(1):119-139.

## Examples

``` r
if (requireNamespace("adabag", quietly = TRUE)) {
 data(iris)
 model <- cla_boosting("Species", mfinal = 10)
 model <- fit(model, iris)
 pred <- predict(model, iris)
 eval <- evaluate(model, adjust_class_label(iris$Species), pred)
 eval$metrics
}
#>   accuracy TP  TN FP FN precision recall sensitivity specificity f1
#> 1        1 50 100  0  0         1      1           1           1  1
```
