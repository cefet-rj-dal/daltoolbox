# Transform rules with a rule filter

Experiment Line
[`transform()`](https://cefet-rj-dal.github.io/daltoolbox/reference/transform.md)
entry point for rule filters; delegates to
[`pat_filter_rules()`](https://cefet-rj-dal.github.io/daltoolbox/reference/pat_filter_rules.md).

## Usage

``` r
# S3 method for class 'pat_rule_filter'
transform(obj, data, reference = NULL, ...)
```

## Arguments

- obj:

  A rule filter created with
  [`pat_rule_filter_none()`](https://cefet-rj-dal.github.io/daltoolbox/reference/pat_rule_filter_none.md),
  [`pat_rule_filter_interest()`](https://cefet-rj-dal.github.io/daltoolbox/reference/pat_rule_filter_interest.md),
  or
  [`pat_rule_filter_dara()`](https://cefet-rj-dal.github.io/daltoolbox/reference/pat_rule_filter_dara.md).

- data:

  An `arules` rules object or a tidy rule data frame to filter.

- reference:

  Optional transaction/reference data used to compute interest measures
  for `arules` rules.

- ...:

  Additional arguments reserved for future filters.

## Value

Filtered rules in the same representation as `data`.
