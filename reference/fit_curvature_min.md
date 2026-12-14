# Minimum curvature analysis (elbow detection)

Computes a smoothing spline over a sequence and returns the
location/value of minimum curvature, complementary to maximum curvature
and useful in elbow detection.

## Usage

``` r
fit_curvature_min()
```

## Value

Returns an object of class fit_curvature_min, which inherits from the
fit_curvature and dal_transform classes. The object contains a list with
the following elements:

- x: The position in which the minimum curvature is reached.

- y: The value where the the minimum curvature occurs.

- yfit: The value of the minimum curvature.

## Examples

``` r
x <- seq(from=1,to=10,by=0.5)
dat <- data.frame(x = x, value = log(x), variable = "log")
myfit <- fit_curvature_min()
res <- transform(myfit, dat$value)
head(res)
#>   x        y          yfit
#> 1 9 1.609438 -9.224359e-08
```
