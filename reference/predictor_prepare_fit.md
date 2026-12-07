# Prepare predictor fit data

Normalizes supervised fit input and records predictor columns by
removing the target attribute from the data columns.

## Usage

``` r
predictor_prepare_fit(obj, data)
```

## Arguments

- obj:

  predictor-like object containing `attribute`

- data:

  training data

## Value

returns a list with the updated object and normalized data
