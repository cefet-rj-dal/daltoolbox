# Adjust factors

Convert a vector to a factor with specified internal levels (`ilevels`)
and labels (`slevels`).

## Usage

``` r
adjust_factor(value, ilevels, slevels)
```

## Arguments

- value:

  vector to be converted into factor

- ilevels:

  order for categorical values

- slevels:

  labels for categorical values

## Value

returns an adjusted factor

## Details

Numeric vectors are first converted to factors with `ilevels` as the
level order, then relabeled to `slevels`.
