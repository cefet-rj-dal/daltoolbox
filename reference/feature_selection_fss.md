# Feature selection by forward stepwise search

Selects numeric predictors using forward stepwise subset search.

## Usage

``` r
feature_selection_fss(attribute, features = NULL)
```

## Arguments

- attribute:

  target attribute name

- features:

  optional vector of feature names (default: all columns except
  `attribute`)

## Value

returns an object of class `feature_selection_fss`

## Details

Adds one predictor at a time (greedy forward selection) and keeps the
subset with the highest adjusted R-squared, which penalizes adding
predictors that do not pay for their complexity. The target attribute
must be numeric.

Implemented with base [`stats::lm`](https://rdrr.io/r/stats/lm.html)
(see references for the method).

## References

Hocking, R. R. (1976). The Analysis and Selection of Variables in Linear
Regression. Biometrics, 32(1):1-49. Miller, A. (2002). Subset Selection
in Regression (2nd ed.). Chapman & Hall/CRC.

## Examples

``` r
data(mtcars)
fs <- feature_selection_fss("mpg")
fs <- fit(fs, mtcars)
fs$selected
#> [1] "wt"   "cyl"  "hp"   "am"   "qsec" "disp"
mtcars_fs <- transform(fs, mtcars)
names(mtcars_fs)
#> [1] "mpg"  "wt"   "cyl"  "hp"   "am"   "qsec" "disp"
```
