# Maximum curvature analysis (elbow detection)

Computes a smoothing spline over a sequence and returns the
location/value of maximum curvature, often used as an "elbow" detector.

## Usage

``` r
fit_curvature_max()
```

## Value

returns an object of class fit_curvature_max, which inherits from the
fit_curvature and dal_transform classes. The object contains a list with
the following elements:

- x: The position in which the maximum curvature is reached.

- y: The value where the the maximum curvature occurs.

- yfit: The value of the maximum curvature.

## Examples

``` r
x <- seq(from=1,to=10,by=0.5)
dat <- data.frame(x = x, value = -log(x), variable = "log")
myfit <- fit_curvature_max()
res <- transform(myfit, dat$value)
head(res)
#>   x         y         yfit
#> 1 9 -1.609438 9.326717e-08
```
