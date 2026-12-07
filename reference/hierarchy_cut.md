# Hierarchy mapping by cut

Create a categorical hierarchy from a numeric attribute using cut
points.

## Usage

``` r
hierarchy_cut(attribute, breaks, labels = NULL, new_attribute = NULL)
```

## Arguments

- attribute:

  numeric attribute to discretize

- breaks:

  numeric breakpoints for `cut`

- labels:

  optional labels for the cut intervals

- new_attribute:

  name of the new attribute (default: "attribute.Level")

## Value

returns an object of class `hierarchy_cut`

## References

Han, J., Kamber, M. and Pei, J. (2011). Data Mining: Concepts and
Techniques (3rd ed.). Morgan Kaufmann. (Concept hierarchy generation)

## Examples

``` r
data(iris)
hc <- hierarchy_cut(
 "Sepal.Length",
 breaks = c(-Inf, 5.5, 6.5, Inf),
 labels = c("baixo", "medio", "alto")
)
iris_h <- transform(hc, iris)
table(iris_h$Sepal.Length.Level)
#> 
#> baixo medio  alto 
#>    59    61    30 
```
