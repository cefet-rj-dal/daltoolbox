# Plot points

Dot chart for multiple series across categories (points only).

## Usage

``` r
plot_points(data, label_x = "", label_y = "", colors = NULL)
```

## Arguments

- data:

  data.frame with category + one or more numeric columns

- label_x:

  x‑axis label

- label_y:

  y‑axis label

- colors:

  optional color vector for series

## Value

returns a ggplot2::ggplot graphic

## Details

Expects a data.frame with category in the first column and one or more
numeric series. Points are colored by series (legend shows original
column names). Supply `colors` to override the palette.

## References

Cleveland, W. S. (1985). The Elements of Graphing Data. Wadsworth.
Wickham, H. (2016). ggplot2: Elegant Graphics for Data Analysis.
Springer.

## Examples

``` r
x <- seq(0, 10, 0.25)
data <- data.frame(x, sin=sin(x), cosine=cos(x)+5)
head(data)
#>      x       sin   cosine
#> 1 0.00 0.0000000 6.000000
#> 2 0.25 0.2474040 5.968912
#> 3 0.50 0.4794255 5.877583
#> 4 0.75 0.6816388 5.731689
#> 5 1.00 0.8414710 5.540302
#> 6 1.25 0.9489846 5.315322

grf <- plot_points(data, colors=c("red", "green"))
plot(grf)
```
