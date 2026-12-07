# Divergent Association Ranking Analysis

Rank attribute values whose ordering diverges between the dataset and
discovered rules.

## Usage

``` r
pat_dara(
  data,
  rules,
  rhs_attr,
  rhs_value = NULL,
  attributes = NULL,
  rule_weight = NULL
)
```

## Arguments

- data:

  Reference data frame.

- rules:

  Tidy rule data frame produced by
  [`pat_rules_tidy()`](https://cefet-rj-dal.github.io/daltoolbox/reference/pat_rules_tidy.md).

- rhs_attr:

  Right-hand-side attribute used by the mined rules.

- rhs_value:

  Optional right-hand-side value used to restrict `data`.

- attributes:

  Optional attributes to compare. Defaults to common columns in `data`
  and `rules`.

- rule_weight:

  Optional numeric column in `rules` used as rule frequency instead of
  one count per rule.

## Value

A list of per-attribute data frames with columns `value`, `dataset`,
`rules`, and `c`.

## Details

DARA compares two value-frequency orderings for each explanatory
attribute: the ordering in a reference dataset, optionally restricted to
a right-hand-side value, and the ordering in a table of association
rules. The right-hand-side attribute is required so it can be excluded
from explanatory divergence. The returned counter `c` increases for
values that are more prominent in rules than in the reference data and
decreases for values that are less prominent in rules.

## References

Baroni, L., Salles, R., Salles, S., Guedes, G., Porto, F., Bezerra, E.,
Barcellos, C., Pedroso, M., & Ogasawara, E. (2020). An analysis of
malaria in the Brazilian Legal Amazon using divergent association rules.
Journal of Biomedical Informatics, 108, 103512.

## Examples

``` r
if (requireNamespace("arules", quietly = TRUE)) {
  data("AdultUCI", package = "arules")
  data <- as.data.frame(AdultUCI)
  data <- data[, c("workclass", "education", "marital-status", "occupation", "income")]
  pm <- fit(pat_apriori(target = "rules", supp = 0.05, conf = 0.6, rhs = "income=small"), data)
  rules <- pat_rules_tidy(discover(pm, data), transactions = data, item_columns = colnames(data))
  ranking <- pat_dara(data, rules, rhs_attr = "income", rhs_value = "small")
  ranking[["marital-status"]]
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
#>                   value dataset rules  c
#> 1    Married-civ-spouse    8284     0 -1
#> 2     Married-AF-spouse      13     0  0
#> 3 Married-spouse-absent     384     0  0
#> 4         Never-married   10192     5  0
#> 5             Separated     959     0  0
#> 6               Widowed     908     0  0
#> 7              Divorced    3980     2  1
```
