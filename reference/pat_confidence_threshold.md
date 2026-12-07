# Pattern confidence threshold strategy

Configure how a minimum confidence threshold is estimated during
[`fit()`](https://cefet-rj-dal.github.io/daltoolbox/reference/fit.md).

## Usage

``` r
pat_confidence_threshold(
  method = c("rhs_baseline", "support_adaptive", "fixed"),
  value = 0.8,
  margin = 0.1,
  scale = 1,
  min = 0.5,
  max = 0.95
)
```

## Arguments

- method:

  Strategy name: `"fixed"`, `"rhs_baseline"`, or `"support_adaptive"`.

- value:

  Fixed confidence used by `"fixed"`.

- margin:

  Added to the RHS baseline confidence for `"rhs_baseline"`.

- scale:

  Multiplicative factor used by `"support_adaptive"`.

- min:

  Minimum allowed confidence.

- max:

  Maximum allowed confidence.

## Value

A `pat_confidence_threshold` object.

## Examples

``` r
pat_confidence_threshold("rhs_baseline", margin = 0.1, min = 0.5)
#> $method
#> [1] "rhs_baseline"
#> 
#> $value
#> [1] 0.8
#> 
#> $margin
#> [1] 0.1
#> 
#> $scale
#> [1] 1
#> 
#> $min
#> [1] 0.5
#> 
#> $max
#> [1] 0.95
#> 
#> attr(,"class")
#> [1] "pat_confidence_threshold" "dal_base"                
pat_confidence_threshold("support_adaptive", min = 0.6, max = 0.9)
#> $method
#> [1] "support_adaptive"
#> 
#> $value
#> [1] 0.8
#> 
#> $margin
#> [1] 0.1
#> 
#> $scale
#> [1] 1
#> 
#> $min
#> [1] 0.6
#> 
#> $max
#> [1] 0.9
#> 
#> attr(,"class")
#> [1] "pat_confidence_threshold" "dal_base"                
```
