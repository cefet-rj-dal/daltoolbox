# Assign parameters

Assign a named list of parameters to matching fields in the object
(best‑effort).

## Usage

``` r
set_params(obj, params)
```

## Arguments

- obj:

  object of class dal_base

- params:

  parameters to set obj

## Value

returns an object with parameters set

## Examples

``` r
obj <- set_params(dal_base(), list(x = 0))
```
