# Outlier removal by Gaussian 3-sigma rule

Removes outliers from numeric columns using the 3‑sigma rule under a
Gaussian assumption: values outside mean ± alpha·sd are flagged as
outliers.

## Usage

``` r
outliers_gaussian(alpha = 3)
```

## Arguments

- alpha:

  gaussian threshold (default 3)

## Value

returns an outlier object

## References

Pukelsheim, F. (1994). The Three Sigma Rule. The American Statistician
48(2):88–91.

## Examples

``` r
# code for outlier removal
out_obj <- outliers_gaussian() # class for outlier analysis
out_obj <- fit(out_obj, iris) # computing boundaries
iris.clean <- transform(out_obj, iris) # returning cleaned dataset

#inspection of cleaned dataset
nrow(iris.clean)
#> [1] 149

idx <- attr(iris.clean, "idx")
table(idx)
#> idx
#> FALSE  TRUE 
#>   149     1 
iris.outliers_gaussian <- iris[idx,]
iris.outliers_gaussian
#>    Sepal.Length Sepal.Width Petal.Length Petal.Width Species
#> 16          5.7         4.4          1.5         0.4  setosa
```
