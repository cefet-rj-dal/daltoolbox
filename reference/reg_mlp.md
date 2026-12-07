# MLP for regression

Multi-Layer Perceptron regression using
[`nnet::nnet`](https://rdrr.io/pkg/nnet/man/nnet.html) (single hidden
layer).

## Usage

``` r
reg_mlp(attribute, size = NULL, decay = 0.05, maxit = 1000)
```

## Arguments

- attribute:

  attribute target to model building

- size:

  number of neurons in hidden layers

- decay:

  decay learning rate

- maxit:

  number of maximum iterations for training

## Value

returns a object of class `reg_mlp`

## Details

Feedforward neural network with `size` hidden units and L2
regularization controlled by `decay`. Data should be scaled for stable
training.

## References

Bishop, C. M. (1995). Neural Networks for Pattern Recognition. Oxford
University Press.

## Examples

``` r
data(Boston)
model <- reg_mlp("medv", size=5, decay=0.54)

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
#> 1 13.01429 0.1257805 0.7717736
```
