# Plot boxplot

Boxplots for each numeric column of a data.frame.

## Usage

``` r
plot_boxplot(data, label_x = "", label_y = "", colors = NULL, barwidth = 0.25)
```

## Arguments

- data:

  data.frame with one or more numeric columns

- label_x:

  x‑axis label

- label_y:

  y‑axis label

- colors:

  optional fill color for boxes

- barwidth:

  width of the box (numeric)

## Value

returns a ggplot2::ggplot graphic

## Details

The data is melted to long format and a box is drawn per original
column. If `colors` is provided, a constant fill is applied to all
boxes. Use `barwidth` to control box width.

## References

Tukey, J. W. (1977). Exploratory Data Analysis. Addison-Wesley. Wickham,
H. (2016). ggplot2: Elegant Graphics for Data Analysis. Springer.

## Examples

``` r
grf <- plot_boxplot(iris, colors="white")
#> Using Species as id variables
plot(grf)
```
