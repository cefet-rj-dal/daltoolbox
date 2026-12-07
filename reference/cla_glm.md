# Logistic regression (GLM)

Logistic regression classifier using
[`stats::glm`](https://rdrr.io/r/stats/glm.html) with binomial family.

## Usage

``` r
cla_glm(attribute, positive, features = NULL, threshold = 0.5)
```

## Arguments

- attribute:

  target attribute name

- positive:

  positive class label

- features:

  optional vector of feature names (default: all except attribute)

- threshold:

  probability threshold for positive class

## Value

returns a `cla_glm` object

## References

Nelder, J. A. and Wedderburn, R. W. M. (1972). Generalized Linear
Models. Journal of the Royal Statistical Society, Series A,
135(3):370-384. Hosmer, D. W. and Lemeshow, S. (2000). Applied Logistic
Regression (2nd ed.). Wiley.

## Examples

``` r
data(iris)
iris_bin <- iris
iris_bin$IsVersicolor <- factor(ifelse(
 iris_bin$Species == "versicolor",
 "versicolor",
 "not_versicolor"
))
model <- cla_glm("IsVersicolor", positive = "versicolor")
model <- suppressWarnings(fit(model, iris_bin))
pred <- predict(model, iris_bin)
eval <- evaluate(model, adjust_class_label(iris_bin$IsVersicolor), pred)
eval$metrics
#>   accuracy  TP TN FP FN precision recall sensitivity specificity f1
#> 1        1 100 50  0  0         1      1           1           1  1
```
