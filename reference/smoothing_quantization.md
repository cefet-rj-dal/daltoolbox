# Smoothing by quantization (k-means)

Quantize a numeric vector into `n` levels using k‑means on the values
and replace each value by its cluster mean (vector quantization).

## Usage

``` r
smoothing_quantization(n)
```

## Arguments

- n:

  number of bins

## Value

returns an object of class `smoothing_quantization`

## References

MacQueen, J. (1967). Some Methods for classification and Analysis of
Multivariate Observations.

## Examples

``` r
data(iris)
obj <- smoothing_quantization(n = 2)
obj <- fit(obj, iris$Sepal.Length)
sl.bi <- transform(obj, iris$Sepal.Length)
table(sl.bi)
#> sl.bi
#> 5.19875    6.58 
#>      80      70 
obj$interval
#> [1] 4.300000 5.889375 7.900000

bins <- cut(iris$Sepal.Length, unique(obj$interval.adj), FALSE, include.lowest = TRUE)
entro <- evaluate(obj, bins, iris$Species)
entro$entropy
#> [1] 1.097573
```
