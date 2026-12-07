# Missing value removal

Remove rows (or elements) that contain missing values.

## Usage

``` r
na_removal()
```

## Value

returns an object of class `na_removal`

## Details

For data frames or matrices, removes rows with any NA. For vectors,
removes NA values.

## References

Little, R. J. A. and Rubin, D. B. (2019). Statistical Analysis with
Missing Data (3rd ed.). Wiley.

## Examples

``` r
data(iris)
iris.na <- iris
iris.na$Sepal.Length[2] <- NA
obj <- na_removal()
iris.clean <- transform(obj, iris.na)
nrow(iris.clean)
#> [1] 149
```
