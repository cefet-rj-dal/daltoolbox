source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolbox/main/examples/seed.R"))
# install.packages("daltoolbox")

library(daltoolbox)

iris_na <- datasets::iris
iris_na$Sepal.Length[c(2, 11, 26)] <- NA
head(iris_na)

ind <- imputation_indicator(features = "missing-only", suffix = "_na")
ind <- daltoolbox::fit(ind, iris_na)
out <- daltoolbox::transform(ind, iris_na)
head(out[, c("Sepal.Length", "Sepal.Length_na")])
sum(out$Sepal.Length_na)
