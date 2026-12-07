# Interesting rule filter

Build a rule filter based on classical interest measures.

## Usage

``` r
pat_rule_filter_interest(
  lift_min = 1,
  kulc_min = NULL,
  ir_max = NULL,
  support_min = NULL,
  confidence_min = NULL,
  count_min = NULL
)
```

## Arguments

- lift_min:

  Minimum lift. Use `NULL` to ignore lift.

- kulc_min:

  Minimum Kulczynski measure. Use `NULL` to ignore Kulczynski.

- ir_max:

  Maximum imbalance ratio. Use `NULL` to ignore imbalance ratio.

- support_min:

  Minimum support. Use `NULL` to ignore support.

- confidence_min:

  Minimum confidence. Use `NULL` to ignore confidence.

- count_min:

  Minimum rule count. Use `NULL` to ignore count.

## Value

A `pat_rule_filter_interest` object.

## Details

This filter follows the usual post-processing step for association
rules: rules are discovered first, then kept only when their interest
measures pass user-defined thresholds. `lift > 1`, high Kulczynski, and
low imbalance ratio are common criteria discussed in association-rule
mining texts such as Han, Kamber, and Pei.

## Examples

``` r
filter <- pat_rule_filter_interest(lift_min = 1, kulc_min = 0.6, ir_max = 0.9)
class(filter)
#> [1] "pat_rule_filter_interest" "pat_rule_filter"         
#> [3] "dal_transform"            "dal_base"                
```
