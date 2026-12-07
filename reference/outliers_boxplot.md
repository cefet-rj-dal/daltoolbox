# Outlier removal by boxplot (IQR rule)

Removes outliers from numeric columns using Tukey's boxplot rule: values
below Q1 - alpha·IQR or above Q3 + alpha·IQR are flagged as outliers.

## Usage

``` r
outliers_boxplot(alpha = 1.5)
```

## Arguments

- alpha:

  boxplot outlier threshold (default 1.5, but can be 3.0 to remove
  extreme values)

## Value

returns an outlier object

## Details

The default `alpha=1.5` corresponds to the standard boxplot whiskers;
`alpha=3` is used for extreme outliers.

## References

Tukey, J. W. (1977). Exploratory Data Analysis. Addison‑Wesley.

## Examples

``` r
# code for outlier removal
out_obj <- outliers_boxplot() # class for outlier analysis
out_obj <- fit(out_obj, iris) # computing boundaries
iris.clean <- transform(out_obj, iris) # returning cleaned dataset

#inspection of cleaned dataset
nrow(iris.clean)
#> [1] 146

idx <- attr(iris.clean, "idx")
table(idx)
#> idx
#> FALSE  TRUE 
#>   146     4 
iris.outliers_boxplot <- iris[idx,]
iris.outliers_boxplot
#>    Sepal.Length Sepal.Width Petal.Length Petal.Width    Species
#> 16          5.7         4.4          1.5         0.4     setosa
#> 33          5.2         4.1          1.5         0.1     setosa
#> 34          5.5         4.2          1.4         0.2     setosa
#> 61          5.0         2.0          3.5         1.0 versicolor
```
