# Plot histogram

Histogram for a numeric column using ggplot2.

## Usage

``` r
plot_hist(data, label_x = "", label_y = "", color = "white", alpha = 0.25)
```

## Arguments

- data:

  data.frame with one numeric column (first column is used if multiple)

- label_x:

  x‑axis label

- label_y:

  y‑axis label

- color:

  fill color

- alpha:

  transparency level (0–1)

## Value

returns a ggplot2::ggplot graphic

## Details

If multiple columns are provided, only the first is used. Breaks are
computed via [`graphics::hist`](https://rdrr.io/r/graphics/hist.html) to
mirror base R binning. `color` controls the fill; `alpha` the
transparency.

## References

Sturges, H. A. (1926). The choice of a class interval. Journal of the
American Statistical Association, 21(153):65-66. Wickham, H. (2016).
ggplot2: Elegant Graphics for Data Analysis. Springer.

## Examples

``` r
grf <- plot_hist(iris |> dplyr::select(Sepal.Width), color=c("blue"))
#> Using  as id variables
plot(grf)
```
