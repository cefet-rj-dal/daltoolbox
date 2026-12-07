# fit dbscan model

Fits a DBSCAN clustering model by setting the `eps` parameter. If `eps`
is not provided, it is estimated based on the k-nearest neighbor
distances. It wraps dbscan library

## Usage

``` r
# S3 method for class 'cluster_dbscan'
fit(obj, data, ...)
```

## Arguments

- obj:

  an object containing the DBSCAN model configuration, including
  `minPts` and optionally `eps`

- data:

  the dataset to use for fitting the model

- ...:

  optional arguments

## Value

returns a fitted obj with the `eps` parameter set
