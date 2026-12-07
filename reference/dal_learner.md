# DAL Learner (base class)

Base ancestor for learning tasks (classification, regression,
clustering, time series). Provides common behavior such as proxying
[`action()`](https://cefet-rj-dal.github.io/daltoolbox/reference/action.md)
to the model‑specific operation (e.g.,
[`predict()`](https://rdrr.io/r/stats/predict.html) for predictors,
[`cluster()`](https://cefet-rj-dal.github.io/daltoolbox/reference/cluster.md)
for clusterers) and an
[`evaluate()`](https://cefet-rj-dal.github.io/daltoolbox/reference/evaluate.md)
generic.

An example of a learner is a decision tree (see `cla_dtree`).

## Usage

``` r
dal_learner()
```

## Value

returns a learner object

## Examples

``` r
#See ?cla_dtree for a classification example using a decision tree
```
