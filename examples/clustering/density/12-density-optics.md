About the method
- `cluster_optics`: density-based ordering and Xi steepness cluster extraction (`dbscan::optics` + `dbscan::extractXi(..., minimum = TRUE)`), capturing multi-scale cluster structure and labeling sparse points as noise (`0`).

Didactic goal: compare OPTICS with DBSCAN and HDBSCAN on the same `iris` workflow by changing only the clusterer constructor.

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

Model configuration.

``` r
model <- cluster_optics(minPts = 10, xi = 0.05)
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
##   0   1   2 
## 115  17  18
```

Evaluate the partition.

``` r
eval <- daltoolbox::evaluate(model, clu, ref)
eval
```

```
## $clusters_entropy
## # A tibble: 3 × 4
##   x        ce   qtd   ceg
##   <fct> <dbl> <int> <dbl>
## 1 0      1.55   115  1.19
## 2 1      0       17  0   
## 3 2      0       18  0   
## 
## $clustering_entropy
## [1] 1.19049
## 
## $data_entropy
## [1] 1.584963
## 
## $metrics
##                metric        value     goal     type
## 1        noise_points 115.00000000 minimize internal
## 2             entropy   1.19049027 minimize external
## 3              purity   0.56666667 maximize external
## 4 adjusted_rand_index   0.09548314 maximize external
```

What to observe
- `extractXi(..., minimum = TRUE)` extracts leaf clusters and numbers them consecutively `1..k`, leaving sparse points as noise (`0`).
- Adjusting `xi` controls how steep a reachability drop must be to define a cluster.

References
- Ankerst, M., Breunig, M. M., Kriegel, H.-P., and Sander, J. (1999). OPTICS: Ordering Points To Identify the Clustering Structure. SIGMOD 1999, 49–60.
- Schubert, E., and Gertz, M. (2018). Improving the Cluster Structure Extracted from OPTICS Plots. LWDA 2018, 318–329.
