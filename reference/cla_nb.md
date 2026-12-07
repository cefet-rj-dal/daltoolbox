# Naive Bayes Classifier

Naive Bayes classification using
[`e1071::naiveBayes`](https://rdrr.io/pkg/e1071/man/naiveBayes.html).

## Usage

``` r
cla_nb(attribute, slevels)
```

## Arguments

- attribute:

  attribute target to model building.

- slevels:

  possible values for the target classification.

## Value

returns a classification object.

## Details

Assumes conditional independence of features given the class label,
enabling fast probabilistic classification.

## References

Mitchell, T. (1997). Machine Learning. McGraw‑Hill. (Naive Bayes)

## Examples

``` r
data(iris)
slevels <- levels(iris$Species)
model <- cla_nb("Species", slevels)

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
#> 1        1 11 19  0  0         1      1           1           1  1
```
