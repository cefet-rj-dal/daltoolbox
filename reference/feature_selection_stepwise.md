# Feature selection by stepwise model selection

Select features using stepwise search over generalized linear models.

## Usage

``` r
feature_selection_stepwise(
  attribute,
  features = NULL,
  direction = "forward",
  family = stats::binomial,
  trace = 0
)
```

## Arguments

- attribute:

  target attribute name

- features:

  optional vector of feature names (default: all columns except
  `attribute`)

- direction:

  stepwise direction: "forward", "backward", or "both"

- family:

  glm family passed to [`stats::glm`](https://rdrr.io/r/stats/glm.html)
  (default: `binomial`)

- trace:

  level of tracing from
  [`stats::step`](https://rdrr.io/r/stats/step.html)

## Value

returns an object of class `feature_selection_stepwise`

## Details

Supports forward, backward, and both directions via
[`stats::step`](https://rdrr.io/r/stats/step.html). With the default
`binomial` family, the target should represent a binary outcome.

## References

Akaike, H. (1974). A New Look at the Statistical Model Identification.
IEEE Transactions on Automatic Control, 19(6):716-723. Hastie, T.,
Tibshirani, R. and Friedman, J. (2009). The Elements of Statistical
Learning (2nd ed.). Springer.

## Examples

``` r
data(Boston)
fs <- feature_selection_stepwise("medv", direction = "forward", family = stats::gaussian)
fs <- fit(fs, Boston)
fs$selected
#>  [1] "lstat"   "rm"      "ptratio" "dis"     "nox"     "chas"    "black"  
#>  [8] "zn"      "crim"    "rad"     "tax"    
transform(fs, Boston) |> names()
#>  [1] "medv"    "lstat"   "rm"      "ptratio" "dis"     "nox"     "chas"   
#>  [8] "black"   "zn"      "crim"    "rad"     "tax"    
```
