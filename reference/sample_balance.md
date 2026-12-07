# Class balancing (up/down sampling)

Balance class distribution using up-sampling or down-sampling.

## Usage

``` r
sample_balance(attribute, method = c("down", "up"))
```

## Arguments

- attribute:

  target class attribute name

- method:

  balancing method: "down" or "up"

## Value

returns an object of class `sample_balance`

## Details

Down-sampling reduces every class to the minority count (without
replacement); up-sampling grows every class to the majority count
(sampling with replacement).

## References

He, H., & Garcia, E. A. (2009). Learning from Imbalanced Data. IEEE
Transactions on Knowledge and Data Engineering, 21(9):1263-1284.

## Examples

``` r
data(iris)
iris_imb <- iris[iris$Species != "setosa", ]
sb <- sample_balance("Species", method = "down")
iris_bal <- transform(sb, iris_imb)
table(iris_bal$Species)
#> 
#>     setosa versicolor  virginica 
#>          0         50         50 
```
