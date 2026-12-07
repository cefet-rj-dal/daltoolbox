# Data sampling abstractions

Base class for sampling strategies that provide train/test splitting and
k‑fold partitioning. Two standard implementations are
[`sample_random()`](https://cefet-rj-dal.github.io/daltoolbox/reference/sample_random.md)
and
[`sample_stratified()`](https://cefet-rj-dal.github.io/daltoolbox/reference/sample_stratified.md).

## Usage

``` r
data_sample()
```

## Value

returns an object of class `data_sample`

## Examples

``` r
#using random sampling
sample <- sample_random()
tt <- train_test(sample, iris)

# distribution of train
table(tt$train$Species)
#> 
#>     setosa versicolor  virginica 
#>         41         39         40 

# preparing dataset into four folds
folds <- k_fold(sample, iris, 4)

# distribution of folds
tbl <- NULL
for (f in folds) {
 tbl <- rbind(tbl, table(f$Species))
}
head(tbl)
#>      setosa versicolor virginica
#> [1,]     13         14        10
#> [2,]     10         13        14
#> [3,]     15         14         9
#> [4,]     12          9        17
```
