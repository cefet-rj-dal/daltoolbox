# Selection of hyperparameters

Generic to select the best hyperparameters from cross‑validation
results; subclasses can override.

## Usage

``` r
select_hyper(obj, hyperparameters)
```

## Arguments

- obj:

  the object or model used for hyperparameter selection.

- hyperparameters:

  data set with hyper parameters and quality measure from execution

## Value

returns the index of selected hyper parameter
