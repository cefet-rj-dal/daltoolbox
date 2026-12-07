# Plot grouped bar

Grouped (side‑by‑side) bar chart for multiple series per category.

## Usage

``` r
plot_groupedbar(data, label_x = "", label_y = "", colors = NULL, alpha = 1)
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

Expects a data.frame where the first column is the category (x) and the
remaining columns are numeric series. Bars are grouped by series.
Provide `colors` with length equal to the number of series to set fills.

## References

Cleveland, W. S. and McGill, R. (1984). Graphical Perception. Journal of
the American Statistical Association, 79(387):531-554. Wickham, H.
(2016). ggplot2: Elegant Graphics for Data Analysis. Springer.

## Examples

``` r
#summarizing iris dataset
data <- iris |> dplyr::group_by(Species) |>
dplyr::summarize(Sepal.Length=mean(Sepal.Length), Sepal.Width=mean(Sepal.Width))
head(data)
#> # A tibble: 3 × 3
#>   Species    Sepal.Length Sepal.Width
#>   <fct>             <dbl>       <dbl>
#> 1 setosa             5.01        3.43
#> 2 versicolor         5.94        2.77
#> 3 virginica          6.59        2.97

#ploting data
grf <- plot_groupedbar(data, colors=c("blue", "red"))
plot(grf)
```
