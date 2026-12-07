# LASSO logistic regression (glmnet)

Logistic regression with L1 penalty using
[`glmnet::cv.glmnet`](https://glmnet.stanford.edu/reference/cv.glmnet.html).

## Usage

``` r
cla_glmnet(attribute, lambda = c("lambda.min", "lambda.1se"))
```

## Arguments

- attribute:

  target attribute name (binary)

- lambda:

  which lambda to use ("lambda.min" or "lambda.1se")

## Value

returns a `cla_glmnet` object

## References

Friedman, J., Hastie, T. and Tibshirani, R. (2010). Regularization Paths
for Generalized Linear Models via Coordinate Descent. Journal of
Statistical Software, 33(1):1-22. Zou, H. and Hastie, T. (2005).
Regularization and variable selection via the elastic net. Journal of
the Royal Statistical Society, Series B, 67(2):301-320.

## Examples

``` r
if (requireNamespace("glmnet", quietly = TRUE)) {
 data(iris)
 iris_bin <- iris
 iris_bin$IsVersicolor <- factor(ifelse(
   iris_bin$Species == "versicolor",
   "versicolor",
   "not_versicolor"
 ))
 model <- cla_glmnet("IsVersicolor")
 model <- fit(model, iris_bin)
 pred <- predict(model, iris_bin)
 eval <- evaluate(model, adjust_class_label(iris_bin$IsVersicolor), pred)
 eval$metrics
}
#>   accuracy TP TN FP FN precision recall sensitivity specificity   f1
#> 1     0.96 97 47  3  3      0.97   0.97        0.97        0.94 0.97
```
