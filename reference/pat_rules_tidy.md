# Tidy association rules

Convert association rules into a tabular representation suitable for
downstream analysis.

## Usage

``` r
pat_rules_tidy(rules, transactions = NULL, item_columns = NULL)
```

## Arguments

- rules:

  An `arules` rules object.

- transactions:

  Optional transaction data used to compute additional interest
  measures.

- item_columns:

  Optional columns to recreate from left-hand-side items.

## Value

A data frame with rule labels, quality measures, and optional item
columns.

## Examples

``` r
if (requireNamespace("arules", quietly = TRUE)) {
  data("AdultUCI", package = "arules")
  data <- as.data.frame(AdultUCI)
  data <- data[, c("workclass", "education", "marital-status", "occupation", "income")]
  pm <- fit(pat_apriori(target = "rules", supp = 0.05, conf = 0.6, rhs = "income=small"), data)
  rules <- pat_rules_tidy(discover(pm, data), transactions = data)
  head(rules)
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
#>                                                   lhs          rhs    support
#> 1                            occupation=Other-service income=small 0.06465747
#> 2                             marital-status=Divorced income=small 0.08148724
#> 3                        marital-status=Never-married income=small 0.20867286
#> 4          workclass=Private,occupation=Other-service income=small 0.05405184
#> 5           workclass=Private,marital-status=Divorced income=small 0.05781909
#> 6 education=Some-college,marital-status=Never-married income=small 0.05896564
#>   confidence   coverage     lift count      kulc        ir
#> 1  0.6414788 0.10079440 1.267440  3158 0.3846148 0.7474797
#> 2  0.6000302 0.13580525 1.185545  3980 0.3805167 0.6607606
#> 3  0.6323758 0.32998239 1.249454 10192 0.5223367 0.2807310
#> 4  0.6507271 0.08306376 1.285713  2640 0.3787616 0.7905651
#> 5  0.6005955 0.09626960 1.186662  2824 0.3574175 0.7526130
#> 6  0.6467550 0.09117153 1.277864  2880 0.3816299 0.7708135
```
