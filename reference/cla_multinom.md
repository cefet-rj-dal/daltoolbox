# Multinomial logistic regression

Multiclass classification using
[`nnet::multinom`](https://rdrr.io/pkg/nnet/man/multinom.html).

## Usage

``` r
cla_multinom(attribute, features = NULL)
```

## Arguments

- attribute:

  target attribute name

- features:

  optional vector of feature names (default: all except attribute)

## Value

returns a `cla_multinom` object

## References

Agresti, A. (2002). Categorical Data Analysis (2nd ed.). Wiley.
Venables, W. N. and Ripley, B. D. (2002). Modern Applied Statistics with
S (4th ed.). Springer.

## Examples

``` r
data(iris)
model <- cla_multinom("Species")
model <- fit(model, iris)
pred <- predict(model, iris)
eval <- evaluate(model, adjust_class_label(iris$Species), pred)
eval$metrics
#>    accuracy TP  TN FP FN precision recall sensitivity specificity f1
#> 1 0.9866667 50 100  0  0         1      1           1           1  1
```
