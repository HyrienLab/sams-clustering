# Hierarchical SAMS Clustering Example
# Demonstrates multi-level clustering

library(rsams)
library(MASS)  # For mvrnorm

set.seed(123)

# Generate sample data with 5 clusters
n <- 5000
D <- 2
data1 <- matrix(rnorm(D * n, mean = 0, sd = 0.25), ncol = D)
data2 <- matrix(rnorm(D * n, mean = 1.5, sd = 0.5), ncol = D)
data3 <- matrix(rnorm(D * n, mean = -1.5, sd = 0.75), ncol = D)
data4 <- MASS::mvrnorm(n = n, mu = c(2, -2),
                       Sigma = matrix(c(0.5, -0.35, -0.35, 0.5), nrow = D))
data5 <- MASS::mvrnorm(n = n, mu = c(-1.5, 1.5),
                       Sigma = matrix(c(0.5, 0.35, 0.35, 0.5), nrow = D))
Y <- rbind(data1, data2, data3, data4, data5)

# Step 0: Initial clustering
cat("=== Step 0: Initial Clustering ===\n")
result <- sams_cluster(Y,
                       rho_k = 0.001,
                       max_iter = 50,
                       max_jump = 0.01,
                       merge_threshold = 0.1,
                       bandwidth_subsample = 0.001,
                       knn_bandwidth = 50,
                       use_parallel = TRUE,
                       verbose = TRUE)

cat("\nStep 0 - Number of clusters:", result$n_clusters, "\n")
cat("Step 0 - Cluster sizes:", table(result$clusters), "\n")

# Store original assignments
original_clusters <- result$clusters

# Plot Step 0
plot(Y, col = result$clusters + 1, pch = 19, cex = 0.5,
     main = "Step 0: Initial Clustering",
     xlab = "X1", ylab = "X2")
points(result$cluster_centers, col = 2:(result$n_clusters + 1), pch = 8, cex = 2, lwd = 2)

# Step 1: Cluster the cluster centers
cat("\n\n=== Step 1: Cluster the Cluster Centers ===\n")

result2 <- sams_cluster(Y,
                        X = result$cluster_centers,
                        rho_k = 0.05,
                        max_iter = 1000,
                        max_jump = 0.1,
                        bandwidth_subsample = 0.001,
                        knn_bandwidth = 50,
                        merge_threshold = 0.25,
                        use_parallel = TRUE,
                        verbose = TRUE)

cat("\nStep 1 - Number of meta-clusters:", result2$n_clusters, "\n")

# Map original data points to meta-clusters
clusters_step1 <- result2$clusters[original_clusters]
cat("Step 1 - Data point cluster sizes:", table(clusters_step1), "\n")

# Plot Step 1
plot(Y, col = clusters_step1 + 1, pch = 19, cex = 0.5,
     main = "Step 1: Meta-Clustering",
     xlab = "X1", ylab = "X2")
points(result2$cluster_centers, col = 2:(result2$n_clusters + 1), pch = 8, cex = 2.5, lwd = 2)


# Step 2: Cluster the meta-cluster centers
cat("\n\n=== Step 2: Cluster the Meta-Cluster Centers ===\n")

result3 <- sams_cluster(Y,
                        X = result2$cluster_centers,
                        rho_k = 0.5,
                        max_iter = 10000,
                        max_jump = 0.2,
                        bandwidth_subsample = 0.001,
                        knn_bandwidth = 50,
                        merge_threshold = 1,
                        use_parallel = TRUE,
                        verbose = TRUE)

cat("\nStep 2 - Number of super-clusters:", result3$n_clusters, "\n")

# Map back through the complete hierarchy
clusters_step2 <- result3$clusters[clusters_step1]
cat("Step 2 - Data point cluster sizes:", table(clusters_step2), "\n")

# Plot Step 2
plot(Y, col = clusters_step2 + 1, pch = 19, cex = 0.5,
     main = "Step 2: Super-Clustering",
     xlab = "X1", ylab = "X2")
points(result3$cluster_centers, col = 2:(result3$n_clusters + 1), pch = 8, cex = 3, lwd = 3)


# Summary
cat("\n=== Hierarchy Summary ===")
cat("\n  Original clusters:", result$n_clusters)
cat("\n  Meta-clusters:", result2$n_clusters)
cat("\n  Super-clusters:", result3$n_clusters)

# Show example mapping for specific points
cat("\n\n=== Example Point Mappings ===")
cat("\nData point 1:")
cat("\n  Step 0:", original_clusters[1])
cat("\n  Step 1:", clusters_step1[1])
cat("\n  Step 2:", clusters_step2[1])
