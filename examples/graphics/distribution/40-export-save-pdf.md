About the feature
- Chart saving: example of exporting with `ggsave()` to PDF, controlling dimensions and units.

Graphics environment setup.

``` r
source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolbox/main/examples/seed.R"))
# installation 
#install.packages("daltoolbox")

# loading DAL
library(daltoolbox) 
```


``` r
library(ggplot2)
library(RColorBrewer)

# color palette
colors <- brewer.pal(4, 'Set1')

# setting the font size for all charts
font <- theme(text = element_text(size=16))
```

Data and chart to export.

``` r
# Scatter data (long format: x, value, variable)

data <- iris |> dplyr::select(x = Sepal.Length, value = Sepal.Width, variable = Species)
head(data)
```

```
##     x value variable
## 1 5.1   3.5   setosa
## 2 4.9   3.0   setosa
## 3 4.7   3.2   setosa
## 4 4.6   3.1   setosa
## 5 5.0   3.6   setosa
## 6 5.4   3.9   setosa
```


``` r
# Scatter chart

# Shows the relationship between two numeric variables, coloured by group.

# More info: https://en.wikipedia.org/wiki/Scatter_plot

grf <- plot_scatter(data, colors=colors[1:3]) + font
plot(grf)
```

![plot of chunk unnamed-chunk-4](fig/40-export-save-pdf/unnamed-chunk-4-1.png)

Export to PDF with `ggsave`.

``` r
ggsave("scatter.pdf", width = 5, height = 4, units = "cm")
```

References
- Wickham, H. (2016). ggplot2: Elegant Graphics for Data Analysis. Springer. (ggsave)
