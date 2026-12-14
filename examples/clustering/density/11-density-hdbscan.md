About the method
- `cluster_hdbscan`: hierarchical density-based clustering that discovers clusters of varying density without requiring a fixed `eps` radius and labels sparse points as noise (`0`).

Didactic goal: extend the density-based clustering line of experiment from DBSCAN to HDBSCAN, keeping the exact same `fit()` / `cluster()` / `evaluate()` workflow.

Environment setup.

``` r
source(url("https://raw.githubusercontent.com/cefet-rj-dal/daltoolbox/main/examples/seed.R"))
# install.packages("daltoolbox")

library(daltoolbox)
```

Load data and separate predictors from the reference labels used only for interpretation.

``` r
iris <- datasets::iris
x <- iris[, 1:4]
ref <- iris$Species
head(x)
```

```
##   Sepal.Length Sepal.Width Petal.Length Petal.Width
## 1          5.1         3.5          1.4         0.2
## 2          4.9         3.0          1.4         0.2
## 3          4.7         3.2          1.3         0.2
## 4          4.6         3.1          1.5         0.2
## 5          5.0         3.6          1.4         0.2
## 6          5.4         3.9          1.7         0.4
```

Model configuration. As with DBSCAN, the internal metric tracks the number of noise points (`noise_points`), while external evaluation compares the partition against `iris$Species`.

``` r
model <- cluster_hdbscan(minPts = 5)
```

Fit the model and obtain cluster labels.

``` r
set_example_seed()
model <- daltoolbox::fit(model, x)
clu <- daltoolbox::cluster(model, x)
table(clu)
```

```
## clu
##   1   2 
## 100  50
```

Evaluate the partition.

``` r
eval <- daltoolbox::evaluate(model, clu, ref)
eval
```

```
## $clusters_entropy
## # A tibble: 2 × 4
##   x        ce   qtd   ceg
##   <fct> <dbl> <int> <dbl>
## 1 1         1   100 0.667
## 2 2         0    50 0    
## 
## $clustering_entropy
## [1] 0.6666667
## 
## $data_entropy
## [1] 1.584963
## 
## $metrics
##                metric     value     goal     type
## 1        noise_points 0.0000000 minimize internal
## 2             entropy 0.6666667 minimize external
## 3              purity 0.6666667 maximize external
## 4 adjusted_rand_index 0.5681159 maximize external
```

What to observe
- HDBSCAN removes the need to choose a global `eps` threshold, relying primarily on `minPts`.
- Sparse observations can remain labeled as noise (`0`).

References
- Campello, R. J. G. B., Moulavi, D., and Sander, J. (2013). Density-Based Clustering Based on Hierarchical Density Estimates. PAKDD 2013, 160–172.
- Zhao, Y., and Karypis, G. (2001). Criterion functions for document clustering.
