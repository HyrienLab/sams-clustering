# Non-Gaussian SAMS Clustering Example
# Demonstrates SAMS on a 2-component mixture with non-Gaussian clusters:
# - Banana-shaped (half-moon) cluster
# - Skewed distribution cluster
# with class imbalance (25% vs 75%)

library(rsams)

set.seed(123)

# Generate non-Gaussian 2D mixture data
# Total: 1,000 points with 25%/75% split
cat("=== Generating Non-Gaussian 2D Mixture Data ===\n")
data <- generate_nongaussian_2d(
  n = 1000,
  prop_banana = 0.35,
  seed = 123
)

Y <- data$Y
true_clusters <- data$true_clusters

cat(sprintf("Generated %d points:\n", nrow(Y)))
cat(sprintf("  Banana cluster (half-moon): %d points (%.1f%%)\n",
            data$n_banana, 100 * data$n_banana / nrow(Y)))
cat(sprintf("  Skewed cluster: %d points (%.1f%%)\n",
            data$n_skewed, 100 * data$n_skewed / nrow(Y)))

# Define colors (purple and grey-violet)
cluster_colors <- c("#9B59B6", "#7F8C8D")  # Purple, Grey-violet

# Step 0: Initial fine-grained clustering
cat("\n=== Step 0: Initial Clustering ===\n")
result <- sams_cluster(Y,
                       rho_k = 0.01,
                       max_iter = 100,
                       max_jump = 0.02,
                       merge_threshold = 0.2,
                       use_parallel = TRUE,
                       verbose = TRUE)

cat("\nStep 0 - Number of clusters:", result$n_clusters, "\n")
cat("Step 0 - Cluster sizes:", table(result$clusters), "\n")

original_clusters <- result$clusters

# Plot Step 0
plot(Y, col = rainbow(result$n_clusters)[result$clusters], pch = 19, cex = 0.5,
     main = paste("Step 0:", result$n_clusters, "clusters"),
     xlab = "X1", ylab = "X2")
points(result$cluster_centers, pch = 4, cex = 1.5, lwd = 2)

# Step 1: Cluster the cluster centers
cat("\n\n=== Step 1: Cluster the Cluster Centers ===\n")
result2 <- sams_cluster(Y,
                        X = result$cluster_centers,
                        rho_k = 0.1,
                        max_iter = 500,
                        max_jump = 0.1,
                        merge_threshold = 0.5,
                        use_parallel = TRUE,
                        verbose = TRUE)

cat("\nStep 1 - Number of meta-clusters:", result2$n_clusters, "\n")

clusters_step1 <- result2$clusters[original_clusters]
cat("Step 1 - Data point cluster sizes:", table(clusters_step1), "\n")

# Plot Step 1
plot(Y, col = rainbow(result2$n_clusters)[clusters_step1], pch = 19, cex = 0.5,
     main = paste("Step 1:", result2$n_clusters, "meta-clusters"),
     xlab = "X1", ylab = "X2")
points(result2$cluster_centers, pch = 4, cex = 2, lwd = 2)

# Step 2: Cluster the meta-cluster centers
cat("\n\n=== Step 2: Cluster the Meta-Cluster Centers ===\n")
result3 <- sams_cluster(Y,
                        X = result2$cluster_centers,
                        rho_k = 0.5,
                        max_iter = 2000,
                        max_jump = 0.2,
                        merge_threshold = 1.5,
                        use_parallel = TRUE,
                        verbose = TRUE)

cat("\nStep 2 - Number of super-clusters:", result3$n_clusters, "\n")

clusters_final <- result3$clusters[clusters_step1]
cat("Step 2 - Data point cluster sizes:", table(clusters_final), "\n")

# Plot Step 2 with matching colors
plot(Y, col = cluster_colors[clusters_final], pch = 19, cex = 0.5,
     main = paste("Step 2:", result3$n_clusters, "final clusters"),
     xlab = "X1", ylab = "X2")
points(result3$cluster_centers, pch = 4, cex = 2.5, lwd = 3)

# Comparison with true clusters
cat("\n\n=== Comparison with True Clusters ===\n")

# Plot true clusters with matching colors
plot(Y, col = cluster_colors[true_clusters], pch = 19, cex = 0.5,
     main = "True Clusters",
     xlab = "X1", ylab = "X2")
legend("topright", legend = c("Banana (25%)", "Skewed (75%)"),
       col = cluster_colors, pch = 19, bg = "white")

# Confusion matrix
confusion <- table(True = true_clusters, SAMS = clusters_final)
cat("\nConfusion Matrix:\n")
print(confusion)

# Calculate clustering accuracy (best permutation)
if (result3$n_clusters == 2) {
  accuracy1 <- sum(diag(confusion)) / sum(confusion)
  accuracy2 <- sum(confusion[1, 2], confusion[2, 1]) / sum(confusion)
  accuracy <- max(accuracy1, accuracy2)
  cat(sprintf("\nClustering accuracy: %.2f%%\n", 100 * accuracy))
}

# Summary
cat("\n=== Hierarchical Clustering Summary ===\n")
cat(sprintf("  Total points: %d\n", nrow(Y)))
cat(sprintf("  True clusters: 2 (banana: %d, skewed: %d)\n",
            data$n_banana, data$n_skewed))
cat(sprintf("  Step 0 clusters: %d\n", result$n_clusters))
cat(sprintf("  Step 1 meta-clusters: %d\n", result2$n_clusters))
cat(sprintf("  Step 2 final clusters: %d\n", result3$n_clusters))
