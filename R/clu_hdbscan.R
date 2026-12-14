#'@title HDBSCAN
#'@description Hierarchical Density-Based Spatial Clustering of Applications with Noise using `dbscan::hdbscan`.
#'@details HDBSCAN extends DBSCAN by converting it into a hierarchical clustering algorithm
#' and extracting flat clusters based on excess-of-mass stability across varying density
#' levels. Unlike DBSCAN, it does not require a fixed `eps` radius and is controlled primarily
#' by `minPts`. Observations in sparse regions are labeled as noise (`0`).
#'
#' Default evaluation in `cluster_hdbscan()` matches `cluster_dbscan()`:
#'
#' - main metric: `metric_noise_points()`
#' - internal evaluation: `noise_points`
#' - external evaluation: `entropy`, `purity`, `adjusted_rand_index`
#'@param minPts minimum cluster size / core distance neighborhood (integer >= 2)
#'@return returns a `cluster_hdbscan` object
#'@references
#' Campello, R. J. G. B., Moulavi, D., & Sander, J. (2013). Density-Based Clustering Based on
#' Hierarchical Density Estimates. PAKDD 2013, 160-172.
#'
#' Zhao, Y., & Karypis, G. (2001). Criterion functions for document clustering.
#'@examples
#'model <- cluster_hdbscan(minPts = 5)
#'data(iris)
#'model <- fit(model, iris[, 1:4])
#'clu <- cluster(model, iris[, 1:4])
#'table(clu)
#'eval <- evaluate(model, clu, iris$Species)
#'eval
#'@export
cluster_hdbscan <- function(minPts = 5) {
  if (!is.numeric(minPts) || length(minPts) != 1 || minPts < 2) {
    stop("cluster_hdbscan: minPts must be at least 2.", call. = FALSE)
  }
  obj <- clusterer()
  utils <- obj$clu_utils
  obj$minPts <- as.integer(minPts)
  obj$metric <- utils$metric_noise_points
  obj$metric_name <- "noise_points"
  obj$selector <- utils$selector_best
  obj$selector_name <- "best"
  obj$eval_internal <- list(utils$metric_noise_points)
  obj$eval_external <- list(utils$metric_entropy, utils$metric_purity, utils$metric_adjusted_rand_index)

  class(obj) <- append("cluster_hdbscan", class(obj))
  return(obj)
}

#'@importFrom dbscan hdbscan
#'@exportS3Method fit cluster_hdbscan
fit.cluster_hdbscan <- function(obj, data, ...) {
  prepared <- clusterer_prepare_fit(obj, data)
  obj <- prepared$obj
  data <- prepared$data
  obj$model <- dbscan::hdbscan(data, minPts = obj$minPts)
  return(obj)
}

#'@exportS3Method cluster cluster_hdbscan
cluster.cluster_hdbscan <- function(obj, data, ...) {
  obj <- clusterer_require_fitted(obj)
  if (!identical(adjust_data.frame(data), obj$train_data)) {
    stop("cluster_hdbscan does not support clustering new data after fit().", call. = FALSE)
  }
  cluster <- as.integer(obj$model$cluster)
  null_cluster <- length(cluster[cluster == 0])
  cluster <- clusterer_attach_metric(cluster, null_cluster, obj$metric_name)
  return(cluster)
}
