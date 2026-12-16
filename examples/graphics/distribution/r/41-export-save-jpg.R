source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolbox/main/examples/seed.R"))
# installation 
#install.packages("daltoolbox")

# loading DAL
library(daltoolbox) 

library(ggplot2)
library(RColorBrewer)

# color palette
colors <- brewer.pal(4, 'Set1')

# setting the font size for all charts
font <- theme(text = element_text(size=16))

# Scatter data (long format: x, value, variable)

data <- iris |> dplyr::select(x = Sepal.Length, value = Sepal.Width, variable = Species)
head(data)

# Scatter chart

# Shows the relationship between two numeric variables, coloured by group.

# More info: https://en.wikipedia.org/wiki/Scatter_plot

grf <- plot_scatter(data, colors=colors[1:3]) + font
plot(grf)

  jpeg("scatter.jpg", width = 640, height = 480)
  plot(grf)
  dev.off()

ggsave("scatter.png", width = 5, height = 4, units = "cm")
