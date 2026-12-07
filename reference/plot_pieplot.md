# Plot pie

Pie chart from a two‑column data.frame (category, value) using polar
coordinates.

## Usage

``` r
plot_pieplot(
  data,
  label_x = "",
  label_y = "",
  colors = NULL,
  textcolor = "white",
  bordercolor = "black"
)
```

## Arguments

- data:

  two‑column data.frame with category and value

- label_x:

  x‑axis label (unused in pie, kept for symmetry)

- label_y:

  y‑axis label (unused in pie)

- colors:

  vector of slice fills

- textcolor:

  label text color

- bordercolor:

  slice border color

## Value

returns a ggplot2::ggplot graphic

## Details

Slices are sized by the second (numeric) column. Text and border colors
can be customized.

## References

Wickham, H. (2016). ggplot2: Elegant Graphics for Data Analysis.
Springer.

## Examples

``` r
#summarizing iris dataset
data <- iris |> dplyr::group_by(Species) |>
dplyr::summarize(Sepal.Length=mean(Sepal.Length))
head(data)
#> # A tibble: 3 × 2
#>   Species    Sepal.Length
#>   <fct>             <dbl>
#> 1 setosa             5.01
#> 2 versicolor         5.94
#> 3 virginica          6.59

#ploting data
grf <- plot_pieplot(data, colors=c("red", "green", "blue"))
plot(grf)
```
