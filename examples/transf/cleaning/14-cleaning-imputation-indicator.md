About the method
- `imputation_indicator`: adds binary integer (`0`/`1`) indicator columns flagging missing values (`NA`) for columns tracked during `fit()`.

Didactic goal: preserve the missingness signal before applying imputation (`imputation_simple` or `imputation_tree`), without leaking test-set missingness patterns.

Environment setup.

``` r
source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolbox/main/examples/seed.R"))
# install.packages("daltoolbox")

library(daltoolbox)
```

Create a dataset with missing values.

``` r
iris_na <- datasets::iris
iris_na$Sepal.Length[c(2, 11, 26)] <- NA
head(iris_na)
```

```
##   Sepal.Length Sepal.Width Petal.Length Petal.Width Species
## 1          5.1         3.5          1.4         0.2  setosa
## 2           NA         3.0          1.4         0.2  setosa
## 3          4.7         3.2          1.3         0.2  setosa
## 4          4.6         3.1          1.5         0.2  setosa
## 5          5.0         3.6          1.4         0.2  setosa
## 6          5.4         3.9          1.7         0.4  setosa
```

Fit the indicator on the training data and transform.

``` r
ind <- imputation_indicator(features = "missing-only", suffix = "_na")
ind <- daltoolbox::fit(ind, iris_na)
out <- daltoolbox::transform(ind, iris_na)
head(out[, c("Sepal.Length", "Sepal.Length_na")])
```

```
##   Sepal.Length Sepal.Length_na
## 1          5.1               0
## 2           NA               1
## 3          4.7               0
## 4          4.6               0
## 5          5.0               0
## 6          5.4               0
```

``` r
sum(out$Sepal.Length_na)
```

```
## [1] 3
```

What to observe
- Only columns containing `NA` at `fit()` time receive an indicator column when `features = "missing-only"`.
- The resulting `0`/`1` columns can be combined with downstream imputation in a preprocessing pipeline.

References
- Little, R. J. A., and Rubin, D. B. (2019). Statistical Analysis with Missing Data (3rd ed.). Wiley.
- Van Buuren, S. (2018). Flexible Imputation of Missing Data (2nd ed.). CRC Press.
