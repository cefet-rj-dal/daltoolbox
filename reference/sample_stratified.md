# Stratified Sampling

Train/test split and k-fold partitioning that preserve the target class
proportions.

## Usage

``` r
sample_stratified(attribute)
```

## Arguments

- attribute:

  Name of the target attribute whose class proportions should be
  preserved.

## Value

An object of class `sample_stratified`.

## Details

Use this sampler when the response distribution matters, especially in
imbalanced classification problems. Compared with simple random
sampling, it reduces the chance that one split will overrepresent or
underrepresent a class by accident.

## References

Kohavi, R. (1995). A Study of Cross-Validation and Bootstrap for
Accuracy Estimation and Model Selection. IJCAI.

## Examples

``` r
# using stratified sampling
sample <- sample_stratified("Species")
tt <- train_test(sample, iris)

# distribution of train
table(tt$train$Species)
#> 
#>     setosa versicolor  virginica 
#>         40         40         40 

# preparing dataset into four folds
folds <- k_fold(sample, iris, 4)

# distribution of folds
tbl <- NULL
for (f in folds) {
  tbl <- rbind(tbl, table(f$Species))
}
head(tbl)
#>      setosa versicolor virginica
#> [1,]     12         12        12
#> [2,]     13         13        13
#> [3,]     12         12        12
#> [4,]     13         13        13
```
