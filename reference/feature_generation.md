# Feature generation

Create new features from existing columns using named expressions.

## Usage

``` r
feature_generation(...)
```

## Arguments

- ...:

  named expressions that compute new features

## Value

returns an object of class `feature_generation`

## References

Kuhn, M. and Johnson, K. (2019). Feature Engineering and Selection: A
Practical Approach for Predictive Models. CRC Press. Han, J., Kamber, M.
and Pei, J. (2011). Data Mining: Concepts and Techniques (3rd ed.).
Morgan Kaufmann. (Attribute construction)

## Examples

``` r
data(iris)
gen <- feature_generation(
 Sepal.Area = Sepal.Length * Sepal.Width,
 Petal.Area = Petal.Length * Petal.Width,
 Sepal.Ratio = Sepal.Length / Sepal.Width
)
iris_feat <- transform(gen, iris)
head(iris_feat)
#>   Sepal.Length Sepal.Width Petal.Length Petal.Width Species Sepal.Area
#> 1          5.1         3.5          1.4         0.2  setosa      17.85
#> 2          4.9         3.0          1.4         0.2  setosa      14.70
#> 3          4.7         3.2          1.3         0.2  setosa      15.04
#> 4          4.6         3.1          1.5         0.2  setosa      14.26
#> 5          5.0         3.6          1.4         0.2  setosa      18.00
#> 6          5.4         3.9          1.7         0.4  setosa      21.06
#>   Petal.Area Sepal.Ratio
#> 1       0.28    1.457143
#> 2       0.28    1.633333
#> 3       0.26    1.468750
#> 4       0.30    1.483871
#> 5       0.28    1.388889
#> 6       0.68    1.384615
```
