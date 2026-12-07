# Categorical mapping (one‑hot encoding)

Convert a factor column into dummy variables (one‑hot encoding) using
`model.matrix` without intercept. Each level becomes a separate binary
column named `<attribute>_<level>`.

## Usage

``` r
categ_mapping(attribute)
```

## Arguments

- attribute:

  attribute to be categorized.

## Value

returns the input data frame with the attribute replaced by one binary
column per category (`<attribute>_<level>`); all other columns are
preserved.

## Details

The remaining columns are kept and the original attribute is replaced in
place by its one-hot dummy columns (appended at the end). Keeping the
other columns makes the transform safe to use inside a preprocessing
pipeline.

## References

Kuhn, M. and Johnson, K. (2013). Applied Predictive Modeling. Springer.
Han, J., Kamber, M. and Pei, J. (2011). Data Mining: Concepts and
Techniques (3rd ed.). Morgan Kaufmann.

## Examples

``` r
cm <- categ_mapping("Species")
iris_cm <- transform(cm, iris)

# can be made in a single column
species <- iris[,"Species", drop=FALSE]
iris_cm <- transform(cm, species)
```
