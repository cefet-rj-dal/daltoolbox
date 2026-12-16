About the transformation
- `categ_mapping`: converts a categorical column into binary variables (one‑hot), using one output column per category.


``` r
source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolbox/main/examples/seed.R"))
# Categorical mapping
# A categorical attribute with $n$ distinct values can be mapped into $n$ binary (one‑hot) attributes.

# installation 
#install.packages("daltoolbox")

# loading DAL
library(daltoolbox)
```

Apply one-hot mapping to the `Species` column in a data frame.

``` r
# dataset for the example 

iris <- datasets::iris
head(iris)
```

```
##   Sepal.Length Sepal.Width Petal.Length Petal.Width Species
## 1          5.1         3.5          1.4         0.2  setosa
## 2          4.9         3.0          1.4         0.2  setosa
## 3          4.7         3.2          1.3         0.2  setosa
## 4          4.6         3.1          1.5         0.2  setosa
## 5          5.0         3.6          1.4         0.2  setosa
## 6          5.4         3.9          1.7         0.4  setosa
```


``` r
# creating the categorical mapping

cm <- categ_mapping("Species")
iris_cm <- transform(cm, iris)
print(head(iris_cm))
```

```
##   Sepal.Length Sepal.Width Petal.Length Petal.Width Species_setosa
## 1          5.1         3.5          1.4         0.2              1
## 2          4.9         3.0          1.4         0.2              1
## 3          4.7         3.2          1.3         0.2              1
## 4          4.6         3.1          1.5         0.2              1
## 5          5.0         3.6          1.4         0.2              1
## 6          5.4         3.9          1.7         0.4              1
##   Species_versicolor Species_virginica
## 1                  0                 0
## 2                  0                 0
## 3                  0                 0
## 4                  0                 0
## 5                  0                 0
## 6                  0                 0
```


``` r
# creating the categorical mapping
# It can be done from a single column, but it must be a data frame

diris <- iris[,"Species", drop=FALSE]
head(diris)
```

```
##   Species
## 1  setosa
## 2  setosa
## 3  setosa
## 4  setosa
## 5  setosa
## 6  setosa
```


``` r
iris_cm <- transform(cm, diris)
print(head(iris_cm))
```

```
##   Species_setosa Species_versicolor Species_virginica
## 1              1                  0                 0
## 2              1                  0                 0
## 3              1                  0                 0
## 4              1                  0                 0
## 5              1                  0                 0
## 6              1                  0                 0
```

References
- Bishop, C. M. (2006). Pattern Recognition and Machine Learning. Springer. (1-of-K/one-hot encoding)

