# Random Sampling

Train/test split and k-fold partitioning by simple random sampling.

## Usage

``` r
sample_random()
```

## Value

An object of class `sample_random`.

## Details

This is the simplest partitioning strategy in `daltoolbox`. It is a good
starting point when the dataset is reasonably balanced and the user
wants to understand the train/test workflow before moving to stratified
or more specialized sampling schemes.

## References

Kohavi, R. (1995). A Study of Cross-Validation and Bootstrap for
Accuracy Estimation and Model Selection. IJCAI.

## Examples

``` r
# using random sampling
sample <- sample_random()
tt <- train_test(sample, iris)

# distribution of train
table(tt$train$Species)
#> 
#>     setosa versicolor  virginica 
#>         40         39         41 

# preparing dataset into four folds
folds <- k_fold(sample, iris, 4)

# distribution of folds
tbl <- NULL
for (f in folds) {
  tbl <- rbind(tbl, table(f$Species))
}
head(tbl)
#>      setosa versicolor virginica
#> [1,]     14         11        12
#> [2,]     13         11        13
#> [3,]     11         17        10
#> [4,]     12         11        15
```
