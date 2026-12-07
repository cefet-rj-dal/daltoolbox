# Z-score normalization

Standardize numeric columns to zero mean and unit variance, optionally
rescaled to a target mean (`nmean`) and sd (`nsd`).

## Usage

``` r
zscore(nmean = 0, nsd = 1)
```

## Arguments

- nmean:

  new mean for normalized data

- nsd:

  new standard deviation for normalized data

## Value

returns the z-score transformation object

## Details

For each numeric column j, computes ((x - mean_j)/sd_j) \* nsd + nmean.
Constant columns become `nmean`.

\\zscore = (x - mean(x))/sd(x)\\

## References

Han, J., Kamber, M., Pei, J. (2011). Data Mining: Concepts and
Techniques. (Standardization)

## Examples

``` r
data(iris)
head(iris)
#>   Sepal.Length Sepal.Width Petal.Length Petal.Width Species
#> 1          5.1         3.5          1.4         0.2  setosa
#> 2          4.9         3.0          1.4         0.2  setosa
#> 3          4.7         3.2          1.3         0.2  setosa
#> 4          4.6         3.1          1.5         0.2  setosa
#> 5          5.0         3.6          1.4         0.2  setosa
#> 6          5.4         3.9          1.7         0.4  setosa

trans <- zscore()
trans <- fit(trans, iris)
tiris <- transform(trans, iris)
head(tiris)
#>   Sepal.Length Sepal.Width Petal.Length Petal.Width Species
#> 1   -0.8976739  1.01560199    -1.335752   -1.311052  setosa
#> 2   -1.1392005 -0.13153881    -1.335752   -1.311052  setosa
#> 3   -1.3807271  0.32731751    -1.392399   -1.311052  setosa
#> 4   -1.5014904  0.09788935    -1.279104   -1.311052  setosa
#> 5   -1.0184372  1.24503015    -1.335752   -1.311052  setosa
#> 6   -0.5353840  1.93331463    -1.165809   -1.048667  setosa

itiris <- inverse_transform(trans, tiris)
head(itiris)
#>   Sepal.Length Sepal.Width Petal.Length Petal.Width Species
#> 1          5.1         3.5          1.4         0.2  setosa
#> 2          4.9         3.0          1.4         0.2  setosa
#> 3          4.7         3.2          1.3         0.2  setosa
#> 4          4.6         3.1          1.5         0.2  setosa
#> 5          5.0         3.6          1.4         0.2  setosa
#> 6          5.4         3.9          1.7         0.4  setosa
```
