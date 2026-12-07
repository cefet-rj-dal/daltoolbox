# K-fold sampling

Split a dataset into `k` folds using a sampling strategy.

## Usage

``` r
k_fold(obj, data, k)
```

## Arguments

- obj:

  an object representing the sampling method

- data:

  dataset to be partitioned

- k:

  number of folds

## Value

returns a list of `k` data frames

## Examples

``` r
#using random sampling
sample <- sample_random()

# preparing dataset into four folds
folds <- k_fold(sample, iris, 4)

# distribution of folds
tbl <- NULL
for (f in folds) {
 tbl <- rbind(tbl, table(f$Species))
}
head(tbl)
#>      setosa versicolor virginica
#> [1,]     13         11        13
#> [2,]     11         11        15
#> [3,]     12         13        13
#> [4,]     14         15         9
```
