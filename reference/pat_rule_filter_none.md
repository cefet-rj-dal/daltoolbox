# No rule filtering

Build an explicit rule filter that leaves discovered rules unchanged.

## Usage

``` r
pat_rule_filter_none()
```

## Value

A `pat_rule_filter_none` object.

## Details

Use this filter when the miner should only discover candidate rules and
skip post-mining interestingness filtering. It is the default rule
filter for association-rule miners.

## Examples

``` r
filter <- pat_rule_filter_none()
class(filter)
#> [1] "pat_rule_filter_none" "pat_rule_filter"      "dal_transform"       
#> [4] "dal_base"            
```
