# Pattern support threshold strategy

Configure how a minimum support threshold is estimated during
[`fit()`](https://cefet-rj-dal.github.io/daltoolbox/reference/fit.md).

## Usage

``` r
pat_support_threshold(
  method = c("curvature", "min_count", "sqrt", "quantile", "density"),
  min_count = 10,
  q = 0.25,
  scale = 1,
  min = 0.001,
  max = 0.5
)
```

## Arguments

- method:

  Strategy name: `"curvature"`, `"min_count"`, `"sqrt"`, `"quantile"`,
  or `"density"`.

- min_count:

  Minimum absolute transaction count for `"min_count"`.

- q:

  Quantile of item frequencies for `"quantile"`.

- scale:

  Multiplicative factor used by `"quantile"` and `"density"`.

- min:

  Minimum allowed support.

- max:

  Maximum allowed support.

## Value

A `pat_support_threshold` object.

## Examples

``` r
pat_support_threshold("curvature")
#> $method
#> [1] "curvature"
#> 
#> $min_count
#> [1] 10
#> 
#> $q
#> [1] 0.25
#> 
#> $scale
#> [1] 1
#> 
#> $min
#> [1] 0.001
#> 
#> $max
#> [1] 0.5
#> 
#> attr(,"class")
#> [1] "pat_support_threshold" "dal_base"             
pat_support_threshold("min_count", min_count = 20)
#> $method
#> [1] "min_count"
#> 
#> $min_count
#> [1] 20
#> 
#> $q
#> [1] 0.25
#> 
#> $scale
#> [1] 1
#> 
#> $min
#> [1] 0.001
#> 
#> $max
#> [1] 0.5
#> 
#> attr(,"class")
#> [1] "pat_support_threshold" "dal_base"             
pat_support_threshold("quantile", q = 0.25, scale = 0.5)
#> $method
#> [1] "quantile"
#> 
#> $min_count
#> [1] 10
#> 
#> $q
#> [1] 0.25
#> 
#> $scale
#> [1] 0.5
#> 
#> $min
#> [1] 0.001
#> 
#> $max
#> [1] 0.5
#> 
#> attr(,"class")
#> [1] "pat_support_threshold" "dal_base"             
```
