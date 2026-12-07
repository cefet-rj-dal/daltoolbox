# Decision Tree for regression

Regression tree using recursive partitioning via the `tree` package.

## Usage

``` r
reg_dtree(attribute)
```

## Arguments

- attribute:

  attribute target to model building.

## Value

returns a decision tree regression object

## Details

Splits are chosen to reduce squared error within nodes; result is an
interpretable set of piecewise constants.

## References

Breiman, L., Friedman, J., Olshen, R., and Stone, C. (1984).
Classification and Regression Trees. Wadsworth.

## Examples

``` r
data(Boston)
model <- reg_dtree("medv")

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
#> 1 31.92682 0.1749375 0.5812532
```
