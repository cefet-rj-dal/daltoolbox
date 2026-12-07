# Boxplot per class

Boxplots of a numeric column grouped by a class label.

## Usage

``` r
plot_boxplot_class(
  data,
  class_label,
  label_x = "",
  label_y = "",
  colors = NULL
)
```

## Arguments

- data:

  data.frame with a grouping column and one numeric column

- class_label:

  name of the grouping (class) column

- label_x:

  x‑axis label

- label_y:

  y‑axis label

- colors:

  optional fill color for the boxes

## Value

returns a ggplot2::ggplot graphic

## Details

Expects a data.frame with the grouping column named in `class_label` and
one numeric column. The function melts to long format and draws
per‑group distributions.

## References

Tukey, J. W. (1977). Exploratory Data Analysis. Addison-Wesley. Wickham,
H. (2016). ggplot2: Elegant Graphics for Data Analysis. Springer.

## Examples

``` r
grf <- plot_boxplot_class(iris |> dplyr::select(Sepal.Width, Species),
class_label = "Species", colors=c("red", "green", "blue"))
plot(grf)
```
