# Plot pixel visualization

Pixel-oriented visualization of a numeric matrix or data.frame.

## Usage

``` r
plot_pixel(
  data,
  colors = NULL,
  title = NULL,
  label_x = "sample",
  label_y = "Attributes"
)
```

## Arguments

- data:

  numeric matrix or data.frame

- colors:

  optional vector of colors for the fill gradient

- title:

  optional plot title

- label_x:

  x-axis label

- label_y:

  y-axis label

## Value

returns a ggplot2::ggplot graphic

## Details

Renders a heatmap-like plot where each cell is a pixel. Useful for
multivariate inspection.

## References

Keim, D. A. (2000). Designing Pixel-Oriented Visualization Techniques:
Theory and Applications. IEEE Transactions on Visualization and Computer
Graphics, 6(1):59-78. Wickham, H. (2016). ggplot2: Elegant Graphics for
Data Analysis. Springer.

## Examples

``` r
data(iris)
grf <- plot_pixel(as.matrix(iris[,1:4]), title = "Iris")
plot(grf)
```
