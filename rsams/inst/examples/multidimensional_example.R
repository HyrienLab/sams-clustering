# Multidimensional SAMS Clustering Example
# Demonstrates clustering in arbitrary dimensions

library(rsams)

set.seed(123)

# PARAMETERS: Adjust these
n_per_cluster <- 1000  # Points per cluster
D <- 4                  # Dimension (try 1, 2, 3, 5, 10, etc.)
n_clusters_true <- 5    # Number of true clusters

cat(sprintf("Generating %d clusters in %d dimensions (%d points total)\n\n",
            n_clusters_true, D, n_per_cluster * n_clusters_true))

# Generate data with multiple clusters
Y_list <- list()

# Create evenly spaced cluster centers along first dimension
cluster_centers <- matrix(0, n_clusters_true, D)
cluster_centers[, 1] <- 3 * (0:(n_clusters_true - 1))

for (i in 1:n_clusters_true) {
  Y_list[[i]] <- t(matrix(rnorm(D * n_per_cluster,
                                mean = cluster_centers[i, ],
                                sd = 0.05),
                          nrow = D))
}
Y <- do.call(rbind, Y_list)

cat("True cluster centers:\n")
print(cluster_centers)

# Step 0: Initial clustering
cat("\n=== Step 0: Initial Clustering ===\n")
result <- sams_cluster(Y,
                       rho_k = 0.05,
                       max_iter = 100,
                       max_jump = 0.01,
                       merge_threshold = 0.1,
                       bandwidth_subsample = 1000,
                       knn_bandwidth = 50,
                       use_parallel = TRUE,
                       verbose = TRUE)

cat("\nStep 0 - Number of clusters:", result$n_clusters, "\n")
cat("Step 0 - Cluster sizes:", table(result$clusters), "\n")

original_clusters <- result$clusters

# Visualize Step 0
plot_clusters(Y, result$clusters, result$cluster_centers,
              "Step 0: Initial Clustering", D)

# Step 1: Cluster the cluster centers
cat("\n\n=== Step 1: Cluster the Cluster Centers ===\n")
result2 <- sams_cluster(Y,
                        X = result$cluster_centers,
                        rho_k = 0.1,
                        max_iter = 1000,
                        max_jump = 0.1,
                        bandwidth_subsample = 0.001,
                        knn_bandwidth = 50,
                        merge_threshold = 0.25,
                        use_parallel = TRUE,
                        verbose = TRUE)

cat("\nStep 1 - Number of meta-clusters:", result2$n_clusters, "\n")

clusters_step1 <- result2$clusters[original_clusters]
cat("Step 1 - Data point cluster sizes:", table(clusters_step1), "\n")

# Visualize Step 1
plot_clusters(Y, clusters_step1, result2$cluster_centers,
              "Step 1: Meta-Clustering", D)

# Step 2: Cluster the meta-cluster centers
cat("\n\n=== Step 2: Cluster the Meta-Cluster Centers ===\n")
result3 <- sams_cluster(Y,
                        X = result2$cluster_centers,
                        rho_k = 0.2,
                        max_iter = 10000,
                        max_jump = 0.2,
                        bandwidth_subsample = 0.1,
                        knn_bandwidth = 50,
                        merge_threshold = 0.5,
                        use_parallel = TRUE,
                        verbose = TRUE)

cat("\nStep 2 - Number of super-clusters:", result3$n_clusters, "\n")

clusters_step2 <- result3$clusters[clusters_step1]
cat("Step 2 - Data point cluster sizes:", table(clusters_step2), "\n")

# Visualize Step 2
plot_clusters(Y, clusters_step2, result3$cluster_centers,
              "Step 2: Super-Clustering", D)

# Summary
cat("\n=== Hierarchical Clustering Summary ===\n")
cat(sprintf("Dimension: %d\n", D))
cat(sprintf("Total points: %d\n", nrow(Y)))
cat(sprintf("True clusters: %d\n", n_clusters_true))
cat(sprintf("Step 0 clusters: %d\n", result$n_clusters))
cat(sprintf("Step 1 meta-clusters: %d\n", result2$n_clusters))
cat(sprintf("Step 2 super-clusters: %d\n", result3$n_clusters))
