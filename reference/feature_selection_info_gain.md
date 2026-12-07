# Feature selection by information gain

Rank and select features using information gain with optional
discretization.

## Usage

``` r
feature_selection_info_gain(
  attribute,
  features = NULL,
  top = NULL,
  cutoff = 0,
  bins = 3
)
```

## Arguments

- attribute:

  target attribute name

- features:

  optional vector of feature names (default: all columns except
  `attribute`)

- top:

  optional number of top features to keep

- cutoff:

  minimum information gain to keep a feature (default: 0)

- bins:

  number of quantile bins for numeric features

## Value

returns an object of class `feature_selection_info_gain`

## Details

Numeric predictors are discretized by quantile bins before computing
entropy-based information gain.

## References

Quinlan, J. R. (1986). Induction of Decision Trees. Machine Learning,
1(1):81-106. Cover, T. M. and Thomas, J. A. (2006). Elements of
Information Theory (2nd ed.). Wiley.

## Examples

``` r
data(iris)
fg <- feature_generation(
 IsVersicolor = ifelse(Species == "versicolor", "versicolor", "not_versicolor")
)
iris_bin <- transform(fg, iris)
iris_bin$IsVersicolor <- factor(iris_bin$IsVersicolor)
fs <- feature_selection_info_gain("IsVersicolor", top = 2)
fs <- fit(fs, iris_bin)
fs$selected
#> [1] "Sepal.Width"  "Sepal.Length"
iris_fs <- transform(fs, iris_bin)
names(iris_fs)
#> [1] "IsVersicolor" "Sepal.Width"  "Sepal.Length"
```
