# Smoothing (binning/quantization)

Family of smoothing methods that reduce noise by replacing values with
the mean of a bin. Supported strategies include equal‑interval bins,
equal‑frequency (quantile) bins, k-means quantization, and class-aware
clustering.

## Usage

``` r
smoothing(n)
```

## Arguments

- n:

  number of bins

## Value

returns an object of class `smoothing`

## Details

The smoothing level is controlled by `n` (number of bins/levels). The
base helper `tune()` chooses `n` by locating the elbow (maximum
curvature) of the MSE curve across candidates. Concrete subclasses may
override that criterion when supervision is required. After
[`fit()`](https://cefet-rj-dal.github.io/daltoolbox/reference/fit.md),
values are mapped to bin means via
[`transform()`](https://cefet-rj-dal.github.io/daltoolbox/reference/transform.md).

## References

Han, J., Kamber, M. and Pei, J. (2011). Data Mining: Concepts and
Techniques (3rd ed.). Morgan Kaufmann. (Discretization)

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
