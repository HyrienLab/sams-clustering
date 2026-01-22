# Plotting helper functions for SAMS clustering results

#' Plot SAMS Clustering Results
#'
#' Visualizes clustering results from \code{sams_cluster} with automatic
#' handling of different dimensionalities. For 1D data, shows points on a line.
#' For 2D data, creates a scatter plot. For 3D data, uses scatterplot3d if
#' available. For higher dimensions, shows pairwise projections and PCA.
#'
#' @param Y Numeric matrix. The data that was clustered (n x p).
#' @param clusters Integer vector. Cluster assignments from sams_cluster.
#' @param centers Numeric matrix or NULL. Cluster centers to overlay.
#' @param title Character. Plot title (default "Clustering Results").
#' @param D Integer or NULL. Dimension of data. If NULL, inferred from ncol(Y).
#'
#' @return Invisibly returns NULL. Called for its side effect of producing plots.
#'
#' @export
#'
#' @examples
#' \dontrun{
#' # Generate and cluster data
#' set.seed(123)
#' Y <- rbind(
#'   matrix(rnorm(200, mean = 0), ncol = 2),
#'   matrix(rnorm(200, mean = 3), ncol = 2)
#' )
#' result <- sams_cluster(Y, merge_threshold = 0.5)
#'
#' # Plot results
#' plot_clusters(Y, result$clusters, result$cluster_centers)
#' }
plot_clusters <- function(Y, clusters, centers = NULL, title = "Clustering Results", D = NULL) {
  if (is.null(D)) {
    D <- ncol(Y)
  }

  n_clusters <- max(clusters)
  colors <- clusters + 1

  if (D == 1) {
    # 1D: Plot as points on a line with jitter
    graphics::plot(Y[, 1], jitter(rep(0, nrow(Y)), amount = 0.1),
         col = colors, pch = 19, cex = 0.5,
         main = title, xlab = "X1", ylab = "", yaxt = "n")
    if (!is.null(centers)) {
      graphics::points(centers[, 1], rep(0, nrow(centers)),
             col = 2:(n_clusters + 1), pch = 8, cex = 3, lwd = 3)
    }

  } else if (D == 2) {
    # 2D: Standard scatter plot
    graphics::plot(Y[, 1], Y[, 2], col = colors, pch = 19, cex = 0.5,
         main = title, xlab = "X1", ylab = "X2")
    if (!is.null(centers)) {
      graphics::points(centers[, 1], centers[, 2],
             col = 2:(n_clusters + 1), pch = 8, cex = 3, lwd = 3)
    }

  } else if (D == 3) {
    # 3D: Use scatterplot3d if available, otherwise 2D projection
    if (requireNamespace("scatterplot3d", quietly = TRUE)) {
      scatterplot3d::scatterplot3d(Y[, 1], Y[, 2], Y[, 3],
                                   color = colors, pch = 19, cex.symbols = 0.5,
                                   main = title, xlab = "X1", ylab = "X2", zlab = "X3")
      # Note: Adding centers to 3D plot is complex, skipping for now
    } else {
      # Fallback: plot first 2 dimensions
      graphics::plot(Y[, 1], Y[, 2], col = colors, pch = 19, cex = 0.5,
           main = paste(title, "(X1 vs X2 projection)"),
           xlab = "X1", ylab = "X2")
      if (!is.null(centers)) {
        graphics::points(centers[, 1], centers[, 2],
               col = 2:(n_clusters + 1), pch = 8, cex = 3, lwd = 3)
      }
    }

  } else {
    # High-D: Show pairwise plots for first few dimensions
    n_show <- min(3, D)

    if (n_show == 3) {
      oldpar <- graphics::par(mfrow = c(2, 2))
      on.exit(graphics::par(oldpar))

      # X1 vs X2
      graphics::plot(Y[, 1], Y[, 2], col = colors, pch = 19, cex = 0.3,
           main = paste(title, "\n(X1 vs X2)"), xlab = "X1", ylab = "X2")
      if (!is.null(centers)) {
        graphics::points(centers[, 1], centers[, 2],
               col = 2:(n_clusters + 1), pch = 8, cex = 2, lwd = 2)
      }

      # X1 vs X3
      graphics::plot(Y[, 1], Y[, 3], col = colors, pch = 19, cex = 0.3,
           main = "(X1 vs X3)", xlab = "X1", ylab = "X3")
      if (!is.null(centers)) {
        graphics::points(centers[, 1], centers[, 3],
               col = 2:(n_clusters + 1), pch = 8, cex = 2, lwd = 2)
      }

      # X2 vs X3
      graphics::plot(Y[, 2], Y[, 3], col = colors, pch = 19, cex = 0.3,
           main = "(X2 vs X3)", xlab = "X2", ylab = "X3")
      if (!is.null(centers)) {
        graphics::points(centers[, 2], centers[, 3],
               col = 2:(n_clusters + 1), pch = 8, cex = 2, lwd = 2)
      }

      # PCA projection (if more than 3 dimensions)
      if (D > 3) {
        pca <- stats::prcomp(Y, scale. = TRUE)
        Y_pca <- pca$x[, 1:2]
        graphics::plot(Y_pca[, 1], Y_pca[, 2], col = colors, pch = 19, cex = 0.3,
             main = paste("(PCA: PC1 vs PC2)\nD =", D),
             xlab = "PC1", ylab = "PC2")
        if (!is.null(centers)) {
          centers_pca <- stats::predict(pca, centers)[, 1:2]
          graphics::points(centers_pca[, 1], centers_pca[, 2],
                 col = 2:(n_clusters + 1), pch = 8, cex = 2, lwd = 2)
        }
      }
    }
  }

  invisible(NULL)
}
