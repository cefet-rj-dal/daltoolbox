# Predictive imputation base

Base class for supervised imputers that learn one target column from a
set of source columns.

## Usage

``` r
imputation_predictive(target, sources = NULL, method = c("median", "mean"))
```

## Arguments

- target:

  target column to impute

- sources:

  optional vector of predictor column names

- method:

  initial imputation method for numeric source columns: "median" or
  "mean"

## Value

returns an object of class `imputation_predictive`

## Details

The target column is the attribute to be imputed. The source columns are
the predictors used to estimate missing target values. If
`sources = NULL`, all supported columns except the target are used.
Missing values in source columns can be pre-imputed by a simpler method
before fitting the predictive model.

## References

Han, J., Kamber, M. and Pei, J. (2011). Data Mining: Concepts and
Techniques (3rd ed.). Morgan Kaufmann. van Buuren, S. and
Groothuis-Oudshoorn, K. (2011). mice: Multivariate Imputation by Chained
Equations in R. Journal of Statistical Software, 45(3):1-67.

## Examples

``` r
data(iris)
imp <- imputation_predictive(
 "Sepal.Length",
 sources = c("Sepal.Width", "Petal.Length", "Petal.Width", "Species")
)
class(imp)
#> [1] "imputation_predictive" "dal_transform"         "dal_base"             
```
