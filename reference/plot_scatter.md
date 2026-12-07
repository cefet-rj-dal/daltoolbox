# Scatter graph

Scatter plot from a long data.frame with columns named `x`, `value`, and
`variable`.

## Usage

``` r
plot_scatter(data, label_x = "", label_y = "", colors = NULL)
```

## Arguments

- data:

  long data.frame with columns `x`, `value`, `variable`

- label_x:

  x‑axis label

- label_y:

  y‑axis label

- colors:

  optional color(s); for numeric `variable`, supply a gradient as c(low,
  high)

## Value

return a ggplot2::ggplot graphic

## Details

Colors are mapped to `variable`. If `variable` is numeric, a gradient
color scale is used when `colors` is provided.

## References

Cleveland, W. S. and McGill, R. (1984). Graphical Perception. Journal of
the American Statistical Association, 79(387):531-554. Wickham, H.
(2016). ggplot2: Elegant Graphics for Data Analysis. Springer.

## Examples

``` r
grf <- plot_scatter(iris |> dplyr::select(x = Sepal.Length,
value = Sepal.Width, variable = Species),
label_x = "Sepal.Length", label_y = "Sepal.Width",
colors=c("red", "green", "blue"))
plot(grf)
```
