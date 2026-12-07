# Plot Bar Graph

Draw a simple bar chart from a two-column data frame: first column as
categories (`x`), second as values (`y`).

## Usage

``` r
plot_bar(data, label_x = "", label_y = "", colors = NULL, alpha = 1)
```

## Arguments

- data:

  Two-column data frame: category in the first column, numeric values in
  the second.

- label_x:

  Label for the x-axis.

- label_y:

  Label for the y-axis.

- colors:

  Optional fill color.

- alpha:

  Bar transparency between 0 and 1.

## Value

A
[`ggplot2::ggplot`](https://ggplot2.tidyverse.org/reference/ggplot.html)
object.

## Details

If `colors` is provided, a constant fill is used; otherwise ggplot2's
default palette applies. `alpha` controls bar transparency. The first
column is coerced to factor when needed, which makes the function
convenient for quick summaries of grouped values.

## References

Wickham, H. (2016). ggplot2: Elegant Graphics for Data Analysis.
Springer.

## Examples

``` r
# summarizing iris dataset
data <- iris |>
  dplyr::group_by(Species) |>
  dplyr::summarize(Sepal.Length = mean(Sepal.Length))
head(data)
#> # A tibble: 3 × 2
#>   Species    Sepal.Length
#>   <fct>             <dbl>
#> 1 setosa             5.01
#> 2 versicolor         5.94
#> 3 virginica          6.59

# plotting data
grf <- plot_bar(data, colors = "blue")
plot(grf)
```
