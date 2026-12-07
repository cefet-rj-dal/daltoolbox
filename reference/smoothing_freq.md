# Smoothing by equal frequency

Discretize a numeric vector into `n` bins with approximately equal
frequency (quantile cuts), and replace each value by the mean of its
bin.

## Usage

``` r
smoothing_freq(n)
```

## Arguments

- n:

  number of bins

## Value

returns an object of class `smoothing_freq`

## References

Han, J., Kamber, M., Pei, J. (2011). Data Mining: Concepts and
Techniques. (Discretization)

## Examples

``` r
data(iris)
obj <- smoothing_freq(n = 2)
obj <- fit(obj, iris$Sepal.Length)
sl.bi <- transform(obj, iris$Sepal.Length)
table(sl.bi)
#> sl.bi
#> 5.19875    6.58 
#>      80      70 
obj$interval
#> [1] 4.3 5.8 7.9

bins <- cut(iris$Sepal.Length, unique(obj$interval.adj), FALSE, include.lowest = TRUE)
entro <- evaluate(obj, bins, iris$Species)
entro$entropy
#> [1] 1.097573
```
