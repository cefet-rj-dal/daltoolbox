# Random class undersampling

Balance class distributions by randomly reducing all classes to the
minority count.

## Usage

``` r
bal_subsampling(attribute)
```

## Arguments

- attribute:

  target class attribute name

## Value

returns an object of class `bal_subsampling`

## References

He, H. and Garcia, E. A. (2009). Learning from Imbalanced Data. IEEE
Transactions on Knowledge and Data Engineering, 21(9):1263-1284.

## Examples

``` r
data(iris)
iris_imb <- iris[c(1:50, 51:71, 101:111), ]
bal <- bal_subsampling("Species")
iris_bal <- transform(bal, iris_imb)
table(iris_bal$Species)
#> 
#>     setosa versicolor  virginica 
#>         11         11         11 
```
