#'@title OPTICS
#'@description Ordering Points To Identify the Clustering Structure using `dbscan::optics` and `dbscan::extractXi`.
#'@details OPTICS generalizes DBSCAN by ordering observations according to their reachability
#' distances, capturing density-based cluster structure across multiple scales. Leaf clusters
#' are extracted using the Xi steepness criterion (`extractXi(..., minimum = TRUE)`), labeling
#' sparse observations as noise (`0`) and numbering clusters consecutively `1..k`.
#'
#' Default evaluation in `cluster_optics()` matches `cluster_dbscan()`:
#'
#' - main metric: `metric_noise_points()`
#' - internal evaluation: `noise_points`
#' - external evaluation: `entropy`, `purity`, `adjusted_rand_index`
#'@param minPts minimum number of points in a neighborhood (integer >= 2)
#'@param xi steepness threshold for Xi cluster extraction, in (0, 1)
#'@param eps optional upper limit on neighborhood radius (default `NULL` = unrestricted)
#'@return returns a `cluster_optics` object
#'@references
#' Ankerst, M., Breunig, M. M., Kriegel, H.-P., & Sander, J. (1999). OPTICS: Ordering Points
#' To Identify the Clustering Structure. SIGMOD 1999, 49-60.
#'
#' Schubert, E., & Gertz, M. (2018). Improving the Cluster Structure Extracted from OPTICS
#' Plots. LWDA 2018, 318-329.
#'@examples
#'model <- cluster_optics(minPts = 5, xi = 0.05)
#'data(iris)
#'model <- fit(model, iris[, 1:4])
#'clu <- cluster(model, iris[, 1:4])
#'table(clu)
#'eval <- evaluate(model, clu, iris$Species)
#'eval
#'@export
cluster_optics <- function(minPts = 5, xi = 0.05, eps = NULL) {
  if (!is.numeric(minPts) || length(minPts) != 1 || minPts < 2) {
    stop("cluster_optics: minPts must be at least 2.", call. = FALSE)
  }
  if (!is.numeric(xi) || length(xi) != 1 || xi <= 0 || xi >= 1) {
    stop("cluster_optics: xi must be in (0, 1).", call. = FALSE)
  }
  obj <- clusterer()
  utils <- obj$clu_utils
  obj$minPts <- as.integer(minPts)
  obj$xi <- as.numeric(xi)
  obj$eps <- eps
  obj$metric <- utils$metric_noise_points
  obj$metric_name <- "noise_points"
  obj$selector <- utils$selector_best
  obj$selector_name <- "best"
  obj$eval_internal <- list(utils$metric_noise_points)
  obj$eval_external <- list(utils$metric_entropy, utils$metric_purity, utils$metric_adjusted_rand_index)

  class(obj) <- append("cluster_optics", class(obj))
  return(obj)
}

#'@importFrom dbscan optics extractXi
#'@exportS3Method fit cluster_optics
fit.cluster_optics <- function(obj, data, ...) {
  prepared <- clusterer_prepare_fit(obj, data)
  obj <- prepared$obj
  data <- prepared$data
  ordering <- dbscan::optics(data, eps = obj$eps, minPts = obj$minPts)
  extracted <- dbscan::extractXi(ordering, xi = obj$xi, minimum = TRUE)
  raw_cluster <- as.integer(extracted$cluster)
  # Renumber non-noise leaf clusters consecutively 1..k while keeping 0 as noise
  pos <- sort(unique(raw_cluster[raw_cluster > 0L]))
  if (length(pos) > 0L) {
    mapped <- integer(length(raw_cluster))
    mapped[raw_cluster > 0L] <- match(raw_cluster[raw_cluster > 0L], pos)
    extracted$cluster <- mapped
  } else {
    extracted$cluster <- rep(0L, length(raw_cluster))
  }
  obj$model <- extracted
  return(obj)
}

#'@exportS3Method cluster cluster_optics
cluster.cluster_optics <- function(obj, data, ...) {
  obj <- clusterer_require_fitted(obj)
  if (!identical(adjust_data.frame(data), obj$train_data)) {
    stop("cluster_optics does not support clustering new data after fit().", call. = FALSE)
  }
  cluster <- as.integer(obj$model$cluster)
  null_cluster <- length(cluster[cluster == 0])
  cluster <- clusterer_attach_metric(cluster, null_cluster, obj$metric_name)
  return(cluster)
}
