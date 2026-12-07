# Adjust to matrix

Coerce an object to `matrix` if needed (useful before algorithms that
expect matrices).

## Usage

``` r
adjust_matrix(data)
```

## Arguments

- data:

  dataset

## Value

returns an adjusted matrix

## Examples

``` r
data(iris)
mat <- adjust_matrix(iris)
```
