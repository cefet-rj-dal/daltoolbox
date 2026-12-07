# Train-Test Partition

Partition a dataset into training and test sets using a sampling
strategy.

## Usage

``` r
train_test(obj, data, perc = 0.8, ...)
```

## Arguments

- obj:

  an object of a class that supports the `train_test` method

- data:

  dataset to be partitioned

- perc:

  a numeric value between 0 and 1 specifying the proportion of data to
  be used for training

- ...:

  additional optional arguments passed to specific methods.

## Value

returns an list with two elements:

- train: A data frame containing the training set

- test: A data frame containing the test set

## Examples

``` r
#using random sampling
sample <- sample_random()
tt <- train_test(sample, iris)

# distribution of train
table(tt$train$Species)
#> 
#>     setosa versicolor  virginica 
#>         43         39         38 
```
