# Smoothing by equal interval

Discretize a numeric vector into `n` equal‑width intervals (robust
bounds via boxplot whiskers) and replace each value by the bin mean.

## Usage

``` r
smoothing_inter(n)
```

## Arguments

- n:

  number of bins

## Value

returns an object of class `smoothing_inter`

## References

Han, J., Kamber, M., Pei, J. (2011). Data Mining: Concepts and
Techniques. (Discretization)

## Examples

``` r
data(iris)
obj <- smoothing_inter(n = 2)
obj <- fit(obj, iris$Sepal.Length)
sl.bi <- transform(obj, iris$Sepal.Length)
table(sl.bi)
#> sl.bi
#> 5.32842105263158 6.73272727272727 
#>               95               55 
obj$interval
#> [1] 4.3 6.1 7.9

bins <- cut(iris$Sepal.Length, unique(obj$interval.adj), FALSE, include.lowest = TRUE)
entro <- evaluate(obj, bins, iris$Species)
entro$entropy
#> [1] 1.191734
```
