# DAL Tune (base for hyperparameter search)

Base class for hyperparameter optimization that stores a base model, a
fold count, and a parameter grid. Specializations
(classification/regression/clustering) implement the evaluation logic.

## Usage

``` r
dal_tune(base_model, folds = 10, ranges)
```

## Arguments

- base_model:

  base model for tuning

- folds:

  number of folds for cross-validation

- ranges:

  a list of hyperparameter ranges to explore

## Value

returns a `dal_tune` object

## Details

Ranges are expanded via `expand.grid`, and selection is delegated to
[`select_hyper()`](https://cefet-rj-dal.github.io/daltoolbox/reference/select_hyper.md)
which can be overridden by subclasses to implement custom criteria.

## Examples

``` r
#See ?cla_tune for classification tuning
#See ?reg_tune for regression tuning
#See ?ts_tune for time series tuning
```
