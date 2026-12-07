# Adjust categorical mapping

One‑hot encode a factor vector into a matrix of indicator columns.

## Usage

``` r
adjust_class_label(x, valTrue = 1, valFalse = 0)
```

## Arguments

- x:

  vector to be categorized

- valTrue:

  value to represent true

- valFalse:

  value to represent false

## Value

returns an adjusted categorical mapping

## Details

Values are mapped to `valTrue`/`valFalse` (default 1/0). The resulting
matrix has column names equal to levels(x).
