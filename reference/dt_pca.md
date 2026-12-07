# PCA

Principal Component Analysis (PCA) for unsupervised dimensionality
reduction. Transforms correlated variables into orthogonal principal
components ordered by explained variance.

## Usage

``` r
dt_pca(attribute = NULL, components = NULL)
```

## Arguments

- attribute:

  target attribute to model building

- components:

  number of components for PCA

## Value

returns an object of class `dt_pca`

## Details

Fits PCA on (optionally) the numeric predictors only (excluding
`attribute` when provided), removes constant columns, and selects the
number of components by an elbow rule (minimum curvature) unless
`components` is set explicitly. New data are projected with the same
centering and scaling learned during
[`fit()`](https://cefet-rj-dal.github.io/daltoolbox/reference/fit.md).

## References

Pearson, K. (1901). On lines and planes of closest fit to systems of
points in space. Hotelling, H. (1933). Analysis of a complex of
statistical variables into principal components.

## Examples

``` r
mypca <- dt_pca("Species")
# Automatically fitting number of components
mypca <- fit(mypca, iris)
iris.pca <- transform(mypca, iris)
head(iris.pca)
#>         PC1        PC2 Species
#> 1 -2.257141 -0.4784238  setosa
#> 2 -2.074013  0.6718827  setosa
#> 3 -2.356335  0.3407664  setosa
#> 4 -2.291707  0.5953999  setosa
#> 5 -2.381863 -0.6446757  setosa
#> 6 -2.068701 -1.4842053  setosa
head(mypca$pca.transf)
#>                     PC1         PC2
#> Sepal.Length  0.5210659 -0.37741762
#> Sepal.Width  -0.2693474 -0.92329566
#> Petal.Length  0.5804131 -0.02449161
#> Petal.Width   0.5648565 -0.06694199
# Manual establishment of number of components
mypca <- dt_pca("Species", 3)
mypca <- fit(mypca, datasets::iris)
iris.pca <- transform(mypca, iris)
head(iris.pca)
#>         PC1        PC2         PC3 Species
#> 1 -2.257141 -0.4784238  0.12727962  setosa
#> 2 -2.074013  0.6718827  0.23382552  setosa
#> 3 -2.356335  0.3407664 -0.04405390  setosa
#> 4 -2.291707  0.5953999 -0.09098530  setosa
#> 5 -2.381863 -0.6446757 -0.01568565  setosa
#> 6 -2.068701 -1.4842053 -0.02687825  setosa
head(mypca$pca.transf)
#>                     PC1         PC2        PC3
#> Sepal.Length  0.5210659 -0.37741762  0.7195664
#> Sepal.Width  -0.2693474 -0.92329566 -0.2443818
#> Petal.Length  0.5804131 -0.02449161 -0.1421264
#> Petal.Width   0.5648565 -0.06694199 -0.6342727
```
