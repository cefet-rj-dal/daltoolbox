# Pattern mining utilities

Utility object that groups filtering helpers and evaluation metrics for
pattern mining.

## Usage

``` r
patutils()
```

## Value

returns a `patutils` object

## Details

The object groups two kinds of helpers:

- quality-filter builders such as `quality_min()` and `quality_max()`

- descriptive metrics for discovered patterns such as pattern count,
  mean support, mean confidence, mean lift, mean length, and retained
  ratio after filtering

## Examples

``` r
utils <- patutils()
utils$quality_min(confidence = 0.8, lift = 1.1)
#> $min
#> $min$confidence
#> [1] 0.8
#> 
#> $min$lift
#> [1] 1.1
#> 
#> 
```
