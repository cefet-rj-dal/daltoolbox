# Plot dendrogram

Dendrogram plot for an hclust or dendrogram object using ggplot2.

## Usage

``` r
plot_dendrogram(hc, labels = TRUE, label_size = 3, title = NULL)
```

## Arguments

- hc:

  an object of class `hclust` or `dendrogram`

- labels:

  logical; whether to draw leaf labels

- label_size:

  label text size

- title:

  optional plot title

## Value

returns a ggplot2::ggplot graphic

## Details

Converts a dendrogram into line segments and renders it with ggplot2.

## References

Ward, J. H. (1963). Hierarchical Grouping to Optimize an Objective
Function. Journal of the American Statistical Association,
58(301):236-244. Wickham, H. (2016). ggplot2: Elegant Graphics for Data
Analysis. Springer.

## Examples

``` r
data(iris)
hc <- hclust(dist(scale(iris[,1:4])), method = "ward.D2")
grf <- plot_dendrogram(hc)
plot(grf)
```
