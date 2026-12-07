# Tree-based predictive imputation

Impute one target column from a set of source columns using a decision
tree.

## Usage

``` r
imputation_tree(target, sources = NULL, method = c("median", "mean"))
```

## Arguments

- target:

  target column to impute

- sources:

  optional vector of predictor column names (default: all supported
  columns except `target`)

- method:

  initial imputation method for numeric source columns: "median" or
  "mean"

## Value

returns an object of class `imputation_tree`

## Details

The method fits a tree with the observed values of the target column and
uses the source columns as predictors. If source columns contain missing
values, they are first completed with
[`imputation_simple()`](https://cefet-rj-dal.github.io/daltoolbox/reference/imputation_simple.md)
so the tree can be trained and applied. The learned model imputes only
the target column; source columns are preserved in the returned data.

## References

Breiman, L., Friedman, J., Olshen, R., Stone, C. (1984). Classification
and Regression Trees. Wadsworth.

van Buuren, S., Groothuis-Oudshoorn, K. (2011). mice: Multivariate
Imputation by Chained Equations in R. Journal of Statistical Software,
45(3), 1-67.

## Examples

``` r
data(iris)
iris_na <- iris
iris_na$Sepal.Length[c(2, 10, 25)] <- NA

imp <- imputation_tree("Sepal.Length")
imp <- fit(imp, iris_na)
iris_imp <- transform(imp, iris_na)
summary(iris_imp$Sepal.Length)
#>    Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
#>   4.300   5.100   5.800   5.843   6.400   7.900 
sum(is.na(iris_imp$Sepal.Length))
#> [1] 0
```
