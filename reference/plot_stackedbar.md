# Plot stacked bar

Stacked bar chart for multiple series per category.

## Usage

``` r
plot_stackedbar(data, label_x = "", label_y = "", colors = NULL, alpha = 1)
```

## Arguments

- data:

  data.frame with category in first column and series in remaining
  columns

- label_x:

  x‑axis label

- label_y:

  y‑axis label

- colors:

  optional vector of fill colors, one per series

- alpha:

  bar transparency (0–1)

## Value

returns a ggplot2::ggplot graphic

## Details

Expects a data.frame with category in the first column and series in
remaining columns. Bars are stacked within each category. Provide
`colors` (one per series) to control fills.

## References

Cleveland, W. S. and McGill, R. (1984). Graphical Perception. Journal of
the American Statistical Association, 79(387):531-554. Wickham, H.
(2016). ggplot2: Elegant Graphics for Data Analysis. Springer.

## Examples

``` r
#summarizing iris dataset
data <- iris |> dplyr::group_by(Species) |>
dplyr::summarize(Sepal.Length=mean(Sepal.Length), Sepal.Width=mean(Sepal.Width))

#plotting data
grf <- plot_stackedbar(data, colors=c("blue", "red"))
plot(grf)
```
