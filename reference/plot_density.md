# Plot density

Kernel density plot for one or multiple numeric columns.

## Usage

``` r
plot_density(
  data,
  label_x = "",
  label_y = "",
  colors = NULL,
  bin = NULL,
  alpha = 0.25
)
```

## Arguments

- data:

  data.frame with one or more numeric columns

- label_x:

  x‑axis label

- label_y:

  y‑axis label

- colors:

  optional fill color (single column) or vector for groups

- bin:

  optional bin width passed to `geom_density`

- alpha:

  fill transparency (0–1)

## Value

returns a ggplot2::ggplot graphic

## Details

If `data` has multiple numeric columns, densities are overlaid and
filled by column (group). When a single column is provided, `colors` (if
set) is used as a constant fill. The `bin` argument is passed to
`geom_density(binwidth=...)`.

## References

Silverman, B. W. (1986). Density Estimation for Statistics and Data
Analysis. Chapman & Hall. Wickham, H. (2016). ggplot2: Elegant Graphics
for Data Analysis. Springer.

## Examples

``` r
grf <- plot_density(iris |> dplyr::select(Sepal.Width), colors="blue")
#> Using  as id variables
plot(grf)
```
