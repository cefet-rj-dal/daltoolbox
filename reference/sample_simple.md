# Simple sampling

Sample rows or elements with or without replacement.

## Usage

``` r
sample_simple(size, replace = FALSE, prob = NULL)
```

## Arguments

- size:

  number of samples to draw

- replace:

  logical; sample with replacement if TRUE

- prob:

  optional vector of sampling probabilities

## Value

returns an object of class `sample_simple`

## References

Cochran, W. G. (1977). Sampling Techniques (3rd ed.). Wiley.

## Examples

``` r
data(iris)
srswor <- sample_simple(size = 10, replace = FALSE)
srswr <- sample_simple(size = 10, replace = TRUE)
sample_wor <- transform(srswor, iris$Sepal.Length)
sample_wr <- transform(srswr, iris$Sepal.Length)
sample_wor
#>  [1] 5.2 6.3 4.4 6.1 6.4 6.9 7.7 4.3 6.7 6.4
sample_wr
#>  [1] 6.0 5.8 5.1 6.3 6.7 4.4 6.5 7.7 6.4 7.6
```
