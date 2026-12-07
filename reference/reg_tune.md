# Regression tuning (k-fold CV)

Tune hyperparameters of a base regressor via k‑fold cross‑validation
minimizing an error metric (MSE).

## Usage

``` r
reg_tune(base_model, folds = 10, ranges = NULL)
```

## Arguments

- base_model:

  base model for tuning

- folds:

  number of folds for cross-validation

- ranges:

  a list of hyperparameter ranges to explore

## Value

returns a `reg_tune` object.

## References

Kohavi, R. (1995). A Study of Cross-Validation and Bootstrap for
Accuracy Estimation and Model Selection.

## Examples

``` r
# preparing dataset for random sampling
data(Boston)
sr <- sample_random()
sr <- train_test(sr, Boston)
train <- sr$train
test <- sr$test

# hyper parameter setup
tune <- reg_tune(reg_mlp("medv"), folds=3, ranges = list(size=c(3), decay=c(0.1,0.5)))

# hyper parameter optimization
model <- fit(tune, train)

test_prediction <- predict(model, test)
test_predictand <- test[,"medv"]
test_eval <- evaluate(model, test_predictand, test_prediction)
test_eval$metrics
#>        mse     smape        R2
#> 1 17.46487 0.1361387 0.7654386
```
