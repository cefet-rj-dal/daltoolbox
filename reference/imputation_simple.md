# Simple imputation

Impute missing values in mixed datasets using simple statistics.

## Usage

``` r
imputation_simple(method = c("median", "mean"), cols = NULL)
```

## Arguments

- method:

  imputation method for numeric columns: "median" or "mean"

- cols:

  optional vector of column names to impute (default: all supported
  columns)

## Value

returns an object of class `imputation_simple`

## Details

Numeric columns are imputed with the mean or median. Factor, character,
logical, and ordered columns are imputed with the mode (most frequent
observed value). This class is intended as a low-complexity baseline for
preprocessing workflows. The default recommendation of median for
numeric variables follows standard data preprocessing guidance because
it is less sensitive to outliers than the mean, while mode imputation is
the usual baseline for categorical attributes.

## References

Han, J., Kamber, M., Pei, J. (2011). Data Mining: Concepts and
Techniques.

Little, R. J. A., Rubin, D. B. (2019). Statistical Analysis with Missing
Data.

## Examples

``` r
data(iris)
iris_na <- iris
iris_na$Sepal.Length[c(2, 10, 25)] <- NA
iris_na$Species[c(3, 15)] <- NA

imp <- imputation_simple(method = "median")
imp <- fit(imp, iris_na)
iris_imp <- transform(imp, iris_na)
summary(iris_imp$Sepal.Length)
#>    Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
#>   4.300   5.125   5.800   5.862   6.400   7.900 
table(iris_imp$Species, useNA = "ifany")
#> 
#>     setosa versicolor  virginica 
#>         48         52         50 
```
