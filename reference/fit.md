# Fit

Generic to train/adjust an object using provided data and optional
parameters.

## Usage

``` r
fit(obj, ...)
```

## Arguments

- obj:

  object

- ...:

  optional arguments.

## Value

returns a object after fitting

## Examples

``` r
data(iris)
# an example is minmax normalization
trans <- minmax()
trans <- fit(trans, iris)
tiris <- action(trans, iris)
```
