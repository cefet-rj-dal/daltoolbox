# Feature selection by lasso

Selects predictors using L1-regularized regression.

## Usage

``` r
feature_selection_lasso(attribute, features = NULL)
```

## Arguments

- attribute:

  target attribute name

- features:

  optional vector of feature names (default: all numeric columns except
  `attribute`)

## Value

returns an object of class `feature_selection_lasso`

## Details

Fits a lasso path with `glmnet` and keeps predictors with non-zero
coefficients at `lambda.min`. The target attribute must be numeric.

## References

Tibshirani, R. (1996). Regression Shrinkage and Selection via the Lasso.
Journal of the Royal Statistical Society, Series B, 58(1):267-288.
Friedman, J., Hastie, T. and Tibshirani, R. (2010). Regularization Paths
for Generalized Linear Models via Coordinate Descent. Journal of
Statistical Software, 33(1):1-22.

## Examples

``` r
if (requireNamespace("glmnet", quietly = TRUE)) {
 data(Boston)
 fs <- feature_selection_lasso("medv")
 fs <- fit(fs, Boston)
 fs$selected
 boston_fs <- transform(fs, Boston)
 names(boston_fs)
}
#>  [1] "medv"    "crim"    "zn"      "chas"    "nox"     "rm"      "dis"    
#>  [8] "rad"     "tax"     "ptratio" "black"   "lstat"  
```
