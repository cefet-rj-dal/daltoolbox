# Apply a rule filter

Filter association rules using a none, interest, or DARA rule filter.

## Usage

``` r
pat_filter_rules(rules, filter, data = NULL, ...)
```

## Arguments

- rules:

  An `arules` rules object or a tidy rule data frame.

- filter:

  A rule filter produced by
  [`pat_rule_filter_none()`](https://cefet-rj-dal.github.io/daltoolbox/reference/pat_rule_filter_none.md),
  [`pat_rule_filter_interest()`](https://cefet-rj-dal.github.io/daltoolbox/reference/pat_rule_filter_interest.md),
  or
  [`pat_rule_filter_dara()`](https://cefet-rj-dal.github.io/daltoolbox/reference/pat_rule_filter_dara.md).

- data:

  Optional transaction/reference data used to compute interest measures
  for `arules` rules.

- ...:

  Additional arguments reserved for future filters.

## Value

Filtered rules in the same representation as `rules`.

## Examples

``` r
if (requireNamespace("arules", quietly = TRUE)) {
  data("AdultUCI", package = "arules")
  data <- as.data.frame(AdultUCI)
  data <- data[, c("workclass", "education", "marital-status", "occupation", "income")]
  pm <- fit(pat_apriori(target = "rules", supp = 0.05, conf = 0.6, rhs = "income=small"), data)
  rules <- pat_rules_tidy(discover(pm, data), transactions = data)
  filter <- pat_rule_filter_interest(lift_min = 1)
  pat_filter_rules(rules, filter)
}
#> Apriori
#> 
#> Parameter specification:
#>  confidence minval smax arem  aval originalSupport maxtime support minlen
#>         0.6    0.1    1 none FALSE            TRUE       5    0.05      2
#>  maxlen target  ext
#>      10  rules TRUE
#> 
#> Algorithmic control:
#>  filter tree heap memopt load sort verbose
#>     0.1 TRUE TRUE  FALSE TRUE    2    TRUE
#> 
#> Absolute minimum support count: 2442 
#> 
#> set item appearances ...[1 item(s)] done [0.00s].
#> set transactions ...[47 item(s), 48842 transaction(s)] done [0.01s].
#> sorting and recoding items ... [19 item(s)] done [0.00s].
#> creating transaction tree ... done [0.01s].
#> checking subsets of size 1 2 3 4 done [0.00s].
#> writing ... [9 rule(s)] done [0.00s].
#> creating S4 object  ... done [0.00s].
#>                                                                lhs          rhs
#> 1                                         occupation=Other-service income=small
#> 2                                          marital-status=Divorced income=small
#> 3                                     marital-status=Never-married income=small
#> 4                       workclass=Private,occupation=Other-service income=small
#> 5                        workclass=Private,marital-status=Divorced income=small
#> 6              education=Some-college,marital-status=Never-married income=small
#> 7                   education=HS-grad,marital-status=Never-married income=small
#> 8                   workclass=Private,marital-status=Never-married income=small
#> 9 workclass=Private,education=HS-grad,marital-status=Never-married income=small
#>      support confidence   coverage     lift count      kulc        ir
#> 1 0.06465747  0.6414788 0.10079440 1.267440  3158 0.3846148 0.7474797
#> 2 0.08148724  0.6000302 0.13580525 1.185545  3980 0.3805167 0.6607606
#> 3 0.20867286  0.6323758 0.32998239 1.249454 10192 0.5223367 0.2807310
#> 4 0.05405184  0.6507271 0.08306376 1.285713  2640 0.3787616 0.7905651
#> 5 0.05781909  0.6005955 0.09626960 1.186662  2824 0.3574175 0.7526130
#> 6 0.05896564  0.6467550 0.09117153 1.277864  2880 0.3816299 0.7708135
#> 7 0.06230294  0.6514665 0.09563490 1.287173  3043 0.3872826 0.7609306
#> 8 0.16088612  0.6418362 0.25066541 1.268146  7858 0.4798582 0.4286892
#> 9 0.05198395  0.6641381 0.07827280 1.312210  2539 0.3834242 0.8036071
```
