# Smoothing by class-aware clustering

Discretize a numeric attribute into `n` bins by clustering the attribute
together with a one-hot representation of the class label, then
projecting the clusters back to ordered cut points on the numeric axis.

## Usage

``` r
smoothing_cluster(class_label, n)
```

## Arguments

- class_label:

  name of the class attribute

- n:

  number of bins

## Value

returns an object of class `smoothing_cluster`

## References

Han, J., Kamber, M., Pei, J. (2011). Data Mining: Concepts and
Techniques. (Discretization)

## Examples

``` r
data(iris)
cluster_data <- iris[, c("Sepal.Length", "Species")]
obj <- smoothing_cluster("Species", n = 2)
obj <- fit(obj, cluster_data)
sl.bi <- transform(obj, iris$Sepal.Length)
table(sl.bi)
#> sl.bi
#> 5.19875    6.58 
#>      80      70 
obj$interval
#> [1] 4.300000 5.843333 7.900000

bins <- cut(iris$Sepal.Length, unique(obj$interval.adj), FALSE, include.lowest = TRUE)
entro <- evaluate(obj, bins, iris$Species)
entro$entropy
#> [1] 1.097573
```
