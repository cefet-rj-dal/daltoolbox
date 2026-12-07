# Aggregation by groups

Aggregate data by a grouping attribute using named expressions.

## Usage

``` r
aggregation(group, ...)
```

## Arguments

- group:

  grouping column name (string)

- ...:

  named expressions evaluated per group

## Value

returns an object of class `aggregation`

## References

Han, J., Kamber, M. and Pei, J. (2011). Data Mining: Concepts and
Techniques (3rd ed.). Morgan Kaufmann. (Data aggregation)

## Examples

``` r
data(iris)
agg <- aggregation(
 "Species",
 mean_sepal = mean(Sepal.Length),
 sd_sepal = sd(Sepal.Length),
 n = n()
)
iris_agg <- transform(agg, iris)
iris_agg
#>      Species mean_sepal  sd_sepal  n
#> 1     setosa      5.006 0.3524897 50
#> 2 versicolor      5.936 0.5161711 50
#> 3  virginica      6.588 0.6358796 50
```
