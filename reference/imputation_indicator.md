# Missingness indicator

Adds binary integer indicator columns (0/1) flagging missing values.

## Usage

``` r
imputation_indicator(
  features = c("missing-only", "all"),
  cols = NULL,
  suffix = "_na"
)
```

## Arguments

- features:

  `"missing-only"` (default) or `"all"`

- cols:

  optional character vector of columns to inspect (default: all columns)

- suffix:

  suffix appended to each tracked column name (default: `"_na"`)

## Value

returns an object of class `imputation_indicator`

## Details

Missingness itself can carry predictive signal when data are not missing
completely at random (MAR/MNAR). During
[`fit()`](https://cefet-rj-dal.github.io/daltoolbox/reference/fit.md),
the transform identifies which columns to track (either only those with
missing values when `features = "missing-only"` or all candidate columns
when `features = "all"`). During
[`transform()`](https://cefet-rj-dal.github.io/daltoolbox/reference/transform.md),
it appends integer `0`/`1` columns named `<col><suffix>` without leaking
test-set missingness patterns.

## References

Little, R. J. A., & Rubin, D. B. (2019). Statistical Analysis with
Missing Data (3rd ed.). Wiley.

Van Buuren, S. (2018). Flexible Imputation of Missing Data (2nd ed.).
CRC Press.

## Examples

``` r
data(iris)
iris_na <- iris
iris_na$Sepal.Length[c(2, 11, 26)] <- NA
ind <- imputation_indicator()
ind <- fit(ind, iris_na)
out <- transform(ind, iris_na)
head(out[, c("Sepal.Length", "Sepal.Length_na")])
#>   Sepal.Length Sepal.Length_na
#> 1          5.1               0
#> 2           NA               1
#> 3          4.7               0
#> 4          4.6               0
#> 5          5.0               0
#> 6          5.4               0
```
