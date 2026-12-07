# K-Nearest Neighbors (KNN) Regression

KNN regression using
[`FNN::knn.reg`](https://rdrr.io/pkg/FNN/man/knn.reg.html), predicting
by averaging the targets of the k nearest neighbors.

## Usage

``` r
reg_knn(attribute, k)
```

## Arguments

- attribute:

  attribute target to model building

- k:

  number of k neighbors

## Value

returns a knn regression object

## Details

Non‑parametric approach suitable for local smoothing. Sensitive to
feature scaling; consider normalization beforehand.

## References

Altman, N. (1992). An Introduction to Kernel and Nearest-Neighbor
Nonparametric Regression.

## Examples

``` r
data(Boston)
model <- reg_knn("medv", k=3)

# preparing dataset for random sampling
sr <- sample_random()
sr <- train_test(sr, Boston)
train <- sr$train
test <- sr$test

model <- fit(model, train)

test_prediction <- predict(model, test)
test_predictand <- test[,"medv"]
test_eval <- evaluate(model, test_predictand, test_prediction)
test_eval$metrics
#>        mse     smape        R2
#> 1 38.85318 0.1831523 0.5686873
```
