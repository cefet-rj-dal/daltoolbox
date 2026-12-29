# Apriori rules

Frequent itemsets and association rules using
[`arules::apriori`](https://michael.hahsler.net/arules/reference/apriori.html).

## Usage

``` r
pat_apriori(
  target = c("rules", "frequent itemsets"),
  supp = 0,
  conf = 0,
  support_strategy = pat_support_threshold("curvature"),
  confidence_strategy = pat_confidence_threshold(),
  minlen = 2,
  maxlen = 10,
  lhs = NULL,
  rhs = NULL,
  include = NULL,
  exclude = NULL,
  quality_filter = NULL,
  rule_filter = pat_rule_filter_none(),
  control = NULL
)
```

## Arguments

- target:

  mining target: `"rules"` or `"frequent itemsets"`

- supp:

  minimum support threshold. If `0`, estimated during
  [`fit()`](https://cefet-rj-dal.github.io/daltoolbox/reference/fit.md)
  using `support_strategy`.

- conf:

  minimum confidence threshold for rules. If `0`, estimated during
  [`fit()`](https://cefet-rj-dal.github.io/daltoolbox/reference/fit.md)
  using `confidence_strategy`.

- support_strategy:

  support threshold strategy created with
  [`pat_support_threshold()`](https://cefet-rj-dal.github.io/daltoolbox/reference/pat_support_threshold.md)

- confidence_strategy:

  confidence threshold strategy created with
  [`pat_confidence_threshold()`](https://cefet-rj-dal.github.io/daltoolbox/reference/pat_confidence_threshold.md)

- minlen:

  minimum pattern length

- maxlen:

  maximum pattern length

- lhs:

  optional vector of items constrained to the left-hand side of rules

- rhs:

  optional vector of items constrained to the right-hand side of rules

- include:

  optional vector of items allowed in the discovered patterns

- exclude:

  optional vector of items forbidden in the discovered patterns

- quality_filter:

  optional quality filter created with
  [`patutils()`](https://cefet-rj-dal.github.io/daltoolbox/reference/patutils.md)

- rule_filter:

  rule filter created with
  [`pat_rule_filter_none()`](https://cefet-rj-dal.github.io/daltoolbox/reference/pat_rule_filter_none.md),
  [`pat_rule_filter_interest()`](https://cefet-rj-dal.github.io/daltoolbox/reference/pat_rule_filter_interest.md),
  or
  [`pat_rule_filter_dara()`](https://cefet-rj-dal.github.io/daltoolbox/reference/pat_rule_filter_dara.md)

- control:

  list of control parameters

## Value

returns a `pat_apriori` object

## References

Agrawal, R. and Srikant, R. (1994). Fast Algorithms for Mining
Association Rules in Large Databases. Proceedings of the 20th
International Conference on Very Large Data Bases (VLDB), 487-499.

## Examples

``` r
if (requireNamespace("arules", quietly = TRUE)) {
 data("AdultUCI", package = "arules")
 trans <- suppressWarnings(methods::as(as.data.frame(AdultUCI), "transactions"))
 utils <- patutils()
 pm <- pat_apriori(
   target = "rules",
   supp = 0,
   conf = 0,
   support_strategy = pat_support_threshold("curvature"),
   confidence_strategy = pat_confidence_threshold("rhs_baseline", margin = 0.1),
   minlen = 2,
   maxlen = 3,
   rhs = c("native-country=United-States"),
   quality_filter = utils$quality_min(confidence = 0.9, lift = 1.03),
   rule_filter = pat_rule_filter_interest(lift_min = 1),
   control = list(verbose = FALSE)
 )
 pm <- fit(pm, trans)
 rules <- suppressWarnings(discover(pm, trans))
 eval <- evaluate(pm, rules)
 eval$metrics
}
#>            metric     value      type
#> 1   pattern_count 3.0000000 intrinsic
#> 2    mean_support 0.1231113 intrinsic
#> 3 mean_confidence 0.9516825 intrinsic
#> 4       mean_lift 1.0604599 intrinsic
#> 5     mean_length 3.0000000 intrinsic
#> 6  retained_ratio 1.0000000    filter
```
