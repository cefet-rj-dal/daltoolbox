# Adjust to data frame

Coerce an object to `data.frame` if needed (useful for S3 methods in
this package).

## Usage

``` r
adjust_data.frame(data)
```

## Arguments

- data:

  dataset

## Value

returns a data.frame

## Examples

``` r
data(iris)
df <- adjust_data.frame(iris)
```
