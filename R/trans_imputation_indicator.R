#'@title Missingness indicator
#'@description Adds binary integer indicator columns (0/1) flagging missing values.
#'@details Missingness itself can carry predictive signal when data are not missing
#' completely at random (MAR/MNAR). During `fit()`, the transform identifies which
#' columns to track (either only those with missing values when `features = "missing-only"`
#' or all candidate columns when `features = "all"`). During `transform()`, it appends
#' integer `0`/`1` columns named `<col><suffix>` without leaking test-set missingness
#' patterns.
#'@param features `"missing-only"` (default) or `"all"`
#'@param cols optional character vector of columns to inspect (default: all columns)
#'@param suffix suffix appended to each tracked column name (default: `"_na"`)
#'@return returns an object of class `imputation_indicator`
#'@references
#' Little, R. J. A., & Rubin, D. B. (2019). Statistical Analysis with Missing Data (3rd ed.). Wiley.
#'
#' Van Buuren, S. (2018). Flexible Imputation of Missing Data (2nd ed.). CRC Press.
#'@examples
#'data(iris)
#'iris_na <- iris
#'iris_na$Sepal.Length[c(2, 11, 26)] <- NA
#'ind <- imputation_indicator()
#'ind <- fit(ind, iris_na)
#'out <- transform(ind, iris_na)
#'head(out[, c("Sepal.Length", "Sepal.Length_na")])
#'@export
imputation_indicator <- function(features = c("missing-only", "all"),
                                 cols = NULL,
                                 suffix = "_na") {
  features <- match.arg(features)
  obj <- dal_transform()
  obj$features <- features
  obj$cols <- cols
  obj$suffix <- suffix
  obj$tracked_cols <- NULL
  class(obj) <- append("imputation_indicator", class(obj))
  return(obj)
}

#'@exportS3Method fit imputation_indicator
fit.imputation_indicator <- function(obj, data, ...) {
  data <- adjust_data.frame(data)
  candidates <- if (is.null(obj$cols)) names(data) else obj$cols
  if (!all(candidates %in% names(data))) {
    missing_names <- setdiff(candidates, names(data))
    stop(paste0("imputation_indicator: columns not found in data: ",
                paste(missing_names, collapse = ", ")), call. = FALSE)
  }
  if (obj$features == "missing-only") {
    has_na <- vapply(candidates, function(col) any(is.na(data[[col]])), logical(1))
    obj$tracked_cols <- candidates[has_na]
  } else {
    obj$tracked_cols <- candidates
  }
  return(obj)
}

#'@exportS3Method transform imputation_indicator
transform.imputation_indicator <- function(obj, data, ...) {
  if (is.null(obj$tracked_cols)) {
    stop("imputation_indicator: call fit() before transform().", call. = FALSE)
  }
  data <- adjust_data.frame(data)
  for (col in obj$tracked_cols) {
    if (col %in% names(data)) {
      data[[paste0(col, obj$suffix)]] <- as.integer(is.na(data[[col]]))
    }
  }
  return(data)
}
