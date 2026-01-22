# Basic SAMS Clustering Example
# Simple two-cluster demonstration

library(rsams)

set.seed(123)

# Generate sample data - 2000 total points (1000 per cluster)
n_per_cluster <- 1000
data1 <- matrix(rnorm(n_per_cluster * 2, mean = 0, sd = 0.5), ncol = 2)
data2 <- matrix(rnorm(n_per_cluster * 2, mean = 3, sd = 0.5), ncol = 2)
Y <- rbind(data1, data2)

cat("Generated", nrow(Y), "data points in", ncol(Y), "dimensions\n\n")

# Run SAMS clustering
result <- sams_cluster(Y,
                       rho_k = 0.05,
                       use_parallel = TRUE,
                       max_iter = 200,
                       max_jump = 0.01,
                       merge_threshold = 0.5,
                       verbose = TRUE)

cat("\nNumber of clusters found:", result$n_clusters, "\n")
cat("Cluster sizes:", table(result$clusters), "\n")

# Plot results
plot(Y, col = result$clusters + 1, pch = 19, cex = 0.5,
     main = "SAMS Clustering Results",
     xlab = "X1", ylab = "X2")
points(result$final_positions, col = result$clusters + 1, pch = 3, cex = 1.5)
legend("bottomright", legend = paste("Cluster", 1:result$n_clusters),
       col = 2:(result$n_clusters + 1), pch = 19)
