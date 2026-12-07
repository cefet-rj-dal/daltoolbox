# Random Forest for classification

Ensemble classifier of decision trees using
[`randomForest::randomForest`](https://rdrr.io/pkg/randomForest/man/randomForest.html).

## Usage

``` r
cla_rf(attribute, slevels, nodesize = 5, ntree = 10, mtry = NULL)
```

## Arguments

- attribute:

  attribute target to model building

- slevels:

  possible values for the target classification

- nodesize:

  node size

- ntree:

  number of trees

- mtry:

  number of attributes to build tree

## Value

returns a classification object

## Details

Combines many decorrelated trees to reduce variance. Key
hyperparameters: `ntree`, `mtry`, `nodesize`.

## References

Breiman, L. (2001). Random Forests. Machine Learning 45(1):5–32. Liaw,
A. and Wiener, M. (2002). Classification and Regression by randomForest.
R News.

## Examples

``` r
data(iris)
slevels <- levels(iris$Species)
model <- cla_rf("Species", slevels, ntree=5)

# preparing dataset for random sampling
sr <- sample_random()
sr <- train_test(sr, iris)
train <- sr$train
test <- sr$test

model <- fit(model, train)

prediction <- predict(model, test)
predictand <- adjust_class_label(test[,"Species"])
test_eval <- evaluate(model, predictand, prediction)
test_eval$metrics
#>   accuracy TP TN FP FN precision recall sensitivity specificity f1
#> 1        1 14 16  0  0         1      1           1           1  1
```
