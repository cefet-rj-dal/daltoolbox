# k-Fold Training and Test Partition Object

Build one train/test split from a list of folds produced by
cross-validation.

## Usage

``` r
train_test_from_folds(folds, k)
```

## Arguments

- folds:

  Data already partitioned into folds.

- k:

  Fold index to be used as the test set.

## Value

A list with two elements:

- train: data frame containing all folds except the k-th.

- test: data frame corresponding to the k-th fold.

## Details

The k-th fold is returned as the test set and all remaining folds are
concatenated into the training set. This helper makes manual
cross-validation loops easier to explain and reproduce.

## Examples

``` r
# Create k-fold partitions of a dataset (e.g., iris)
folds <- k_fold(sample_random(), iris, k = 5)

# Use the first fold as the test set and combine the remaining folds
# for the training set
train_test_split <- train_test_from_folds(folds, k = 1)

# Display the training set
head(train_test_split$train)
#>     Sepal.Length Sepal.Width Petal.Length Petal.Width    Species
#> 141          6.7         3.1          5.6         2.4  virginica
#> 71           5.9         3.2          4.8         1.8 versicolor
#> 39           4.4         3.0          1.3         0.2     setosa
#> 16           5.7         4.4          1.5         0.4     setosa
#> 1            5.1         3.5          1.4         0.2     setosa
#> 98           6.2         2.9          4.3         1.3 versicolor

# Display the test set
head(train_test_split$test)
#>     Sepal.Length Sepal.Width Petal.Length Petal.Width    Species
#> 84           6.0         2.7          5.1         1.6 versicolor
#> 28           5.2         3.5          1.5         0.2     setosa
#> 138          6.4         3.1          5.5         1.8  virginica
#> 122          5.6         2.8          4.9         2.0  virginica
#> 116          6.4         3.2          5.3         2.3  virginica
#> 55           6.5         2.8          4.6         1.5 versicolor
```
