# Evaluate

Evaluate learner performance. The actual evaluate varies according to
the type of learner (clustering, classification, regression, time series
regression)

## Usage

``` r
evaluate(obj, ...)
```

## Arguments

- obj:

  object

- ...:

  optional arguments

## Value

returns the evaluation

## Examples

``` r
data(iris)
slevels <- levels(iris$Species)
model <- cla_dtree("Species", slevels)
model <- fit(model, iris)
prediction <- predict(model, iris)
predictand <- adjust_class_label(iris[,"Species"])
test_eval <- evaluate(model, predictand, prediction)
test_eval$metrics
#>    accuracy TP  TN FP FN precision recall sensitivity specificity f1
#> 1 0.9733333 50 100  0  0         1      1           1           1  1
```
