# Predictor (base for classification/regression)

Ancestor class for supervised predictors (classification and
regression). Provides a default
[`fit()`](https://cefet-rj-dal.github.io/daltoolbox/reference/fit.md) to
record feature names and proxies
[`action()`](https://cefet-rj-dal.github.io/daltoolbox/reference/action.md)
to [`predict()`](https://rdrr.io/r/stats/predict.html).

An example predictor is a decision tree classifier (`cla_dtree`).

## Usage

``` r
predictor()
```

## Value

returns a predictor object

## Examples

``` r
#See ?cla_dtree for a classification example using a decision tree
```
