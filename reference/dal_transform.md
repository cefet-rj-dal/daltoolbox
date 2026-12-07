# DAL Transform

Base class for data transformations with optional
[`fit()`](https://cefet-rj-dal.github.io/daltoolbox/reference/fit.md)/[`inverse_transform()`](https://cefet-rj-dal.github.io/daltoolbox/reference/inverse_transform.md)
support.

## Usage

``` r
dal_transform()
```

## Value

returns a `dal_transform` object

## Details

The default
[`transform()`](https://cefet-rj-dal.github.io/daltoolbox/reference/transform.md)
calls the underlying `action.default()`; subclasses should implement
`transform.className` and optionally `inverse_transform.className`.

## Examples

``` r
# See ?minmax or ?zscore for examples
```
