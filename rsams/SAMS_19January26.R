# Stochastic Approximation Mean-Shift (SAMS) Algorithm
# Based on Hyrien & Baran (2016)

# Gaussian kernel function
gaussian_kernel <- function(u) {
  (2 * pi)^(-length(u) / 2) * exp(-sum(u^2) / 2)
}

# Derivative of Gaussian kernel
gaussian_kernel_prime <- function(u_squared) {
  -0.5 * gaussian_kernel(sqrt(u_squared))
}

# Compute A_k(x) - Vectorized version
compute_Ak <- function(x, Y_subsample, h, pi_inclusion) {
  n <- nrow(Y_subsample)
  p <- length(x)
  
  # Vectorized computation
  # Compute all differences at once: Y_subsample - x
  diff_matrix <- sweep(Y_subsample, 2, x, "-")  # n × p matrix
  
  # Compute squared norms for each row: ||Y[i] - x||^2 / h[i]^2
  h_matrix <- matrix(rep(h, p), ncol = p)  # n × p matrix of bandwidths
  normalized_diff <- diff_matrix / h_matrix
  norm_sq <- rowSums(normalized_diff^2)  # n × 1 vector
  
  # Gaussian kernel derivative: K'(u) = -0.5 * K(u)
  kernel_vals <- -0.5 * exp(-norm_sq / 2) / ((2 * pi)^(p / 2))
  
  # Weight by 1/pi_i and h_i^(-(p+2))
  weights <- (1 / pi_inclusion) * h^(-(p + 2)) * kernel_vals
  
  # A_k = sum of weights[i] * (Y[i] - x)
  # This is a weighted sum of the difference vectors
  A_k <- colSums(sweep(diff_matrix, 1, weights, "*")) / n
  
  A_k
}

# Compute B_k(x) - Vectorized version
compute_Bk <- function(x, Y_subsample, h, pi_inclusion) {
  n <- nrow(Y_subsample)
  p <- length(x)
  
  # Vectorized computation
  diff_matrix <- sweep(Y_subsample, 2, x, "-")
  h_matrix <- matrix(rep(h, p), ncol = p)
  normalized_diff <- diff_matrix / h_matrix
  norm_sq <- rowSums(normalized_diff^2)
  
  # Gaussian kernel derivative
  kernel_vals <- -0.5 * exp(-norm_sq / 2) / ((2 * pi)^(p / 2))
  
  # Weight by 1/pi_i and h_i^(-(p+2))
  weights <- (1 / pi_inclusion) * h^(-(p + 2)) * kernel_vals
  
  # B_k = sum of weights
  B_k <- sum(weights) / n
  
  B_k
}

# Kesten's adaptive gain coefficient procedure
kesten_gain <- function(k, A_curr, A_prev, gamma_0 = 1, alpha_gamma = 0.51) {
  if (k == 1) {
    return(list(gamma = gamma_0, s = 1))
  }
  
  # Check if A_k+1(x_k)^T * A_k(x_{k-1}) < 0
  if (sum(A_curr * A_prev) < 0) {
    s_new <- attr(A_prev, "s") + 1
  } else {
    s_new <- attr(A_prev, "s")
  }
  
  gamma_new <- gamma_0 / (s_new^alpha_gamma)
  
  list(gamma = gamma_new, s = s_new)
}

# SAMS algorithm for a single trajectory
sams_trajectory <- function(x0, Y, h, rho_k = 0.01, max_iter = 100,
                            eta_0 = 0.001, eta_1 = 1e50,
                            gamma_0 = 1, alpha_gamma = 0.51,
                            beta_k_func = function(k) 1 / k^0.51,
                            stopping_rule = "gradient",
                            epsilon = NULL,
                            max_jump = NULL,
                            verbose = FALSE) {
  
  n <- nrow(Y)
  p <- ncol(Y)
  
  # Initialize
  x_k <- x0
  b_k <- mean(c(eta_0, eta_1))  # b_0 initialization
  trajectory <- matrix(NA, nrow = max_iter + 1, ncol = p)
  trajectory[1, ] <- x0
  
  # For Kesten's procedure
  A_prev <- NULL
  s_k <- 1
  
  # For stopping rule
  if (stopping_rule == "gradient") {
    if (is.null(epsilon)) {
      # Compute initial gradient for all points to set epsilon
      A_initial <- compute_Ak(x0, Y, h, rep(1, n))
      epsilon <- quantile(abs(A_initial), 0.05)
    }
    a_k <- numeric(p)
  }
  
  for (k in 1:max_iter) {
    # Generate two independent subsamples
    n_k <- max(1, floor(rho_k * n))
    
    # Subsample for A_k (Y_{2k})
    idx_A <- sample(1:n, n_k, replace = FALSE)
    Y_subsample_A <- Y[idx_A, , drop = FALSE]
    h_A <- h[idx_A]
    pi_A <- rep(n_k / n, n_k)  # Equal probability sampling
    
    # Subsample for B_k (Y_{2k-1})
    idx_B <- sample(1:n, n_k, replace = FALSE)
    Y_subsample_B <- Y[idx_B, , drop = FALSE]
    h_B <- h[idx_B]
    pi_B <- rep(n_k / n, n_k)
    
    # Compute A_{k+1}(x_k) and B_{k+1}(x_k)
    A_k <- compute_Ak(x_k, Y_subsample_A, h_A, pi_A)
    B_k <- compute_Bk(x_k, Y_subsample_B, h_B, pi_B)
    
    # Update b_k (Equations 4-5)
    beta_k <- beta_k_func(k)
    b_k <- b_k + beta_k * (B_k - b_k)
    b_k_eta <- min(max(b_k, eta_0), eta_1)  # Equation 4
    
    # Compute gain coefficient
    if (is.null(A_prev)) {
      gamma_k <- gamma_0
    } else {
      gain_result <- kesten_gain(k, A_k, A_prev, gamma_0, alpha_gamma)
      gamma_k <- gain_result$gamma
      s_k <- gain_result$s
    }
    
    # Store s_k in A_k for next iteration
    attr(A_k, "s") <- s_k
    A_prev <- A_k
    
    # Update x_k (Equation 3)
    x_k_old <- x_k
    x_k <- x_k - gamma_k * (A_k / b_k_eta)
    
    # Bound the size of the jump if max_jump is specified
    if (!is.null(max_jump)) {
      jump_size <- sqrt(sum((x_k - x_k_old)^2))
      if (jump_size > max_jump) {
        delta <- max_jump / jump_size
        x_k <- x_k_old + delta * (x_k - x_k_old)
        if (verbose) {
          cat("Jump bounded at iteration", k, 
              ": original =", round(jump_size, 4),
              ", bounded =", round(delta * jump_size, 4), "\n")
        }
      }
    }
    
    trajectory[k + 1, ] <- x_k
    
    # Check stopping rule
    if (stopping_rule == "gradient") {
      phi_k <- 1 / k^0.75
      a_k <- a_k + phi_k * (A_k - a_k)
      
      if (max(abs(a_k)) < epsilon) {
        if (verbose) cat("Converged at iteration", k, "\n")
        trajectory <- trajectory[1:(k + 1), ]
        break
      }
    }
  }
  
  list(
    final_position = x_k,
    trajectory = trajectory,
    iterations = k
  )
}

# Full SAMS clustering algorithm
sams_cluster <- function(Y, X = NULL, h = NULL, rho_k = 0.01, max_iter = 100,
                         merge_threshold = 0.1,
                         alpha_1 = NULL, alpha_2 = 1/2,
                         max_jump = NULL,
                         use_parallel = FALSE,
                         n_cores = NULL,
                         knn_refine = NULL,  # Number of nearest neighbors for refinement
                         knn_bandwidth = NULL,  # Use k-NN for bandwidth estimation (faster)
                         bandwidth_subsample = NULL,  # Use subsample for bandwidth calculation
                         smart_init = NULL,  # Smart initialization: sample fraction or NULL for all points
                         smart_init_method = "kmeans++",  # "kmeans++", "random", or "grid"
                         verbose = FALSE) {
  
  # If X is not provided, cluster all points in Y
  if (is.null(X)) {
    X <- Y
  }
  
  n_Y <- nrow(Y)
  n_X <- nrow(X)
  p <- ncol(Y)
  
  # Smart initialization: select representative points to cluster
  X_init <- X
  remaining_X <- NULL
  
  if (!is.null(smart_init)) {
    if (verbose) cat("\n=== Smart Initialization ===\n")
    
    # Determine number of initialization points
    if (smart_init < 1) {
      # Fraction of points
      n_init <- max(10, floor(smart_init * n_X))
    } else {
      # Absolute number
      n_init <- min(smart_init, n_X)
    }
    
    if (verbose) cat("Selecting", n_init, "initialization points from", n_X, "total points\n")
    
    # Select initialization points using specified method
    if (smart_init_method == "kmeans++") {
      # k-means++ style initialization: spread out points
      if (verbose) cat("Using k-means++ style initialization...\n")
      
      init_indices <- rep(FALSE, n_X)
      
      # First point: random
      first_idx <- sample(1:n_X, 1)
      init_indices[first_idx] <- TRUE
      
      # Remaining points: weighted by distance to nearest selected point
      X_matrix <- as.matrix(X)
      min_dists <- rep(Inf, n_X)
      
      for (i in 2:n_init) {
        # Update minimum distances to selected points
        last_selected <- which(init_indices)[i-1]
        dists_to_last <- sqrt(rowSums(sweep(X_matrix, 2, X_matrix[last_selected, ])^2))
        min_dists <- pmin(min_dists, dists_to_last)
        min_dists[init_indices] <- 0
        
        # Select next point with probability proportional to squared distance
        probs <- min_dists^2
        probs <- probs / sum(probs)
        next_idx <- sample(1:n_X, 1, prob = probs)
        init_indices[next_idx] <- TRUE
        
        if (verbose && i %% max(1, floor(n_init / 10)) == 0) {
          cat(sprintf("  Selected %d/%d initialization points\n", i, n_init))
        }
      }
      
      X_init <- X[init_indices, , drop = FALSE]
      remaining_X <- X[!init_indices, , drop = FALSE]
      
    } else if (smart_init_method == "random") {
      # Random sampling
      if (verbose) cat("Using random sampling initialization...\n")
      init_indices <- sample(1:n_X, n_init)
      X_init <- X[init_indices, , drop = FALSE]
      remaining_X <- X[-init_indices, , drop = FALSE]
      
    } else if (smart_init_method == "grid") {
      # Grid-based sampling (works best for low dimensions)
      if (verbose) cat("Using grid-based initialization...\n")
      
      if (p <= 3) {
        # Create grid
        n_per_dim <- ceiling(n_init^(1/p))
        
        grid_points <- list()
        for (dim in 1:p) {
          dim_range <- range(X[, dim])
          grid_points[[dim]] <- seq(dim_range[1], dim_range[2], length.out = n_per_dim)
        }
        
        # Create all combinations
        grid <- as.matrix(expand.grid(grid_points))
        
        # Find nearest data points to grid points
        X_matrix <- as.matrix(X)
        init_indices <- integer(min(nrow(grid), n_init))
        
        for (i in 1:min(nrow(grid), n_init)) {
          dists <- sqrt(rowSums(sweep(X_matrix, 2, grid[i, ])^2))
          init_indices[i] <- which.min(dists)
        }
        
        init_indices <- unique(init_indices)
        X_init <- X[init_indices, , drop = FALSE]
        remaining_X <- X[-init_indices, , drop = FALSE]
        
      } else {
        # Fall back to random for high dimensions
        if (verbose) cat("  Dimension too high for grid, using random sampling\n")
        init_indices <- sample(1:n_X, n_init)
        X_init <- X[init_indices, , drop = FALSE]
        remaining_X <- X[-init_indices, , drop = FALSE]
      }
    }
    
    if (verbose) {
      cat("Selected", nrow(X_init), "initialization points\n")
      cat("Remaining", nrow(remaining_X), "points will be assigned via k-NN\n\n")
    }
  }
  
  # Compute adaptive bandwidths based on Y if not provided
  if (is.null(h)) {
    if (is.null(alpha_1)) {
      alpha_1 <- sd(Y) * n_Y^(-1 / (p + 4))
    }
    
    cat("Computing adaptive bandwidths...\n")
    
    # Determine if we should use subsampling for bandwidth calculation
    Y_bandwidth <- Y
    n_bandwidth <- n_Y
    subsample_indices <- NULL
    
    if (!is.null(bandwidth_subsample)) {
      # Use subsample for bandwidth calculation
      if (bandwidth_subsample < 1) {
        # Fraction of points
        n_bandwidth <- max(100, floor(bandwidth_subsample * n_Y))
      } else {
        # Absolute number
        n_bandwidth <- min(bandwidth_subsample, n_Y)
      }
      
      if (n_bandwidth < n_Y) {
        if (verbose) {
          cat(sprintf("Using subsample of %d points (%.1f%%) for bandwidth calculation\n", 
                      n_bandwidth, 100 * n_bandwidth / n_Y))
        }
        
        subsample_indices <- sample(1:n_Y, n_bandwidth)
        Y_bandwidth <- Y[subsample_indices, , drop = FALSE]
      }
    }
    
    # Pilot density estimate
    h_pilot <- alpha_1
    f_pilot_subsample <- numeric(n_bandwidth)
    
    if (!is.null(knn_bandwidth)) {
      # FAST APPROXIMATION: Use k-nearest neighbors only
      cat(sprintf("Using k-NN approximation with k = %d neighbors (fast method)\n", knn_bandwidth))
      
      Y_bandwidth_matrix <- as.matrix(Y_bandwidth)
      k_actual <- min(knn_bandwidth, n_bandwidth - 1)
      
      if (use_parallel && requireNamespace("parallel", quietly = TRUE)) {
        if (is.null(n_cores)) {
          n_cores <- parallel::detectCores() - 1
        }
        
        cat(sprintf("Using parallel computation with %d cores\n", n_cores))
        cl <- parallel::makeCluster(n_cores)
        parallel::clusterExport(cl, c("Y_bandwidth_matrix", "h_pilot", "p", "k_actual"), 
                                envir = environment())
        
        chunk_size <- ceiling(n_bandwidth / n_cores)
        chunk_list <- split(1:n_bandwidth, ceiling(seq_along(1:n_bandwidth) / chunk_size))
        
        f_pilot_list <- parallel::parLapply(cl, chunk_list, function(chunk_indices) {
          f_vals <- numeric(length(chunk_indices))
          
          for (idx in seq_along(chunk_indices)) {
            i <- chunk_indices[idx]
            diff_matrix <- sweep(Y_bandwidth_matrix, 2, Y_bandwidth_matrix[i, ])
            sq_distances <- rowSums(diff_matrix^2)
            sq_distances[i] <- Inf
            nn_indices <- order(sq_distances)[1:k_actual]
            nn_sq_dist <- sq_distances[nn_indices] / h_pilot^2
            kernel_vals <- exp(-nn_sq_dist / 2) / ((2 * pi)^(p / 2))
            f_vals[idx] <- sum(kernel_vals)
          }
          f_vals
        })
        
        parallel::stopCluster(cl)
        f_pilot_subsample <- unlist(f_pilot_list)
        
      } else {
        # Serial k-NN approximation
        for (i in 1:n_bandwidth) {
          diff_matrix <- sweep(Y_bandwidth_matrix, 2, Y_bandwidth_matrix[i, ])
          sq_distances <- rowSums(diff_matrix^2)
          sq_distances[i] <- Inf
          nn_indices <- order(sq_distances)[1:k_actual]
          nn_sq_dist <- sq_distances[nn_indices] / h_pilot^2
          kernel_vals <- exp(-nn_sq_dist / 2) / ((2 * pi)^(p / 2))
          f_pilot_subsample[i] <- sum(kernel_vals)
          
          if (verbose && i %% max(1, floor(n_bandwidth / 10)) == 0) {
            cat(sprintf("  Bandwidth computation: %.1f%% complete\n", 100 * i / n_bandwidth))
          }
        }
      }
      
      f_pilot_subsample <- f_pilot_subsample / k_actual
      
    } else {
      # EXACT METHOD: Use all points in subsample (still O(n_subsample^2))
      Y_bandwidth_matrix <- as.matrix(Y_bandwidth)
      chunk_size <- min(1000, n_bandwidth)
      n_chunks <- ceiling(n_bandwidth / chunk_size)
      
      if (use_parallel && requireNamespace("parallel", quietly = TRUE)) {
        if (is.null(n_cores)) {
          n_cores <- parallel::detectCores() - 1
        }
        
        cat(sprintf("Using parallel computation with %d cores\n", n_cores))
        cl <- parallel::makeCluster(n_cores)
        parallel::clusterExport(cl, c("Y_bandwidth_matrix", "h_pilot", "p"), 
                                envir = environment())
        
        chunk_list <- split(1:n_bandwidth, ceiling(seq_along(1:n_bandwidth) / chunk_size))
        
        f_pilot_list <- parallel::parLapply(cl, chunk_list, function(chunk_indices) {
          f_vals <- numeric(length(chunk_indices))
          
          for (idx in seq_along(chunk_indices)) {
            i <- chunk_indices[idx]
            diff_matrix <- sweep(Y_bandwidth_matrix, 2, Y_bandwidth_matrix[i, ])
            sq_distances <- rowSums(diff_matrix^2) / h_pilot^2
            kernel_vals <- exp(-sq_distances / 2) / ((2 * pi)^(p / 2))
            kernel_vals[i] <- 0
            f_vals[idx] <- sum(kernel_vals)
          }
          f_vals
        })
        
        parallel::stopCluster(cl)
        f_pilot_subsample <- unlist(f_pilot_list)
        
      } else {
        # Serial version
        for (chunk in 1:n_chunks) {
          start_idx <- (chunk - 1) * chunk_size + 1
          end_idx <- min(chunk * chunk_size, n_bandwidth)
          chunk_indices <- start_idx:end_idx
          
          for (i in chunk_indices) {
            diff_matrix <- sweep(Y_bandwidth_matrix, 2, Y_bandwidth_matrix[i, ])
            sq_distances <- rowSums(diff_matrix^2) / h_pilot^2
            kernel_vals <- exp(-sq_distances / 2) / ((2 * pi)^(p / 2))
            kernel_vals[i] <- 0
            f_pilot_subsample[i] <- sum(kernel_vals)
          }
          
          if (verbose && chunk %% max(1, floor(n_chunks / 10)) == 0) {
            cat(sprintf("  Bandwidth computation: %.1f%% complete\n", 
                        100 * chunk / n_chunks))
          }
        }
      }
      
      f_pilot_subsample <- f_pilot_subsample / (n_bandwidth - 1)
    }
    
    # Now extrapolate bandwidths to all points in Y
    if (!is.null(subsample_indices)) {
      if (verbose) cat("Extrapolating bandwidths to all", n_Y, "points...\n")
      
      # Compute adaptive bandwidth parameters from subsample
      beta_hat <- exp(mean(log(f_pilot_subsample + 1e-10)))
      
      # For each point in Y, estimate density using k-NN to subsample
      f_pilot <- numeric(n_Y)
      Y_matrix <- as.matrix(Y)
      Y_subsample_matrix <- as.matrix(Y_bandwidth)
      
      # Use small k for fast estimation
      k_extrap <- min(20, n_bandwidth)
      
      for (i in 1:n_Y) {
        # Find k nearest points in subsample
        dists_sq <- rowSums(sweep(Y_subsample_matrix, 2, Y_matrix[i, ])^2)
        nn_indices <- order(dists_sq)[1:k_extrap]
        
        # Use average density of nearest subsample points
        f_pilot[i] <- mean(f_pilot_subsample[nn_indices])
      }
      
      if (verbose) cat("Extrapolation complete.\n")
      
    } else {
      f_pilot <- f_pilot_subsample
    }
    
    # Adaptive bandwidth
    beta_hat <- exp(mean(log(f_pilot + 1e-10)))
    lambda_i <- (beta_hat / (f_pilot + 1e-10))^alpha_2
    h <- lambda_i * alpha_1
    
    cat("Bandwidth computation complete.\n")
  }
  
  # Run SAMS for each data point in X_init (initialization points only)
  if (verbose) {
    if (nrow(X_init) == n_Y) {
      cat("Clustering all", nrow(X_init), "points...\n")
    } else {
      cat("Clustering", nrow(X_init), "initialization points using", n_Y, "reference points...\n")
    }
  }
  
  results <- list()
  n_X_init <- nrow(X_init)
  
  if (use_parallel && requireNamespace("parallel", quietly = TRUE)) {
    # PARALLEL PROCESSING OF DATA POINTS
    if (is.null(n_cores)) {
      n_cores <- parallel::detectCores() - 1
    }
    
    cat(sprintf("Processing points in parallel with %d cores...\n", n_cores))
    
    # Create cluster
    cl <- parallel::makeCluster(n_cores)
    
    # Export necessary objects and functions
    parallel::clusterExport(cl, 
                            c("sams_trajectory", "compute_Ak", "compute_Bk",
                              "kesten_gain", "gaussian_kernel", "gaussian_kernel_prime",
                              "Y", "h", "rho_k", "max_iter", "max_jump"),
                            envir = environment())
    
    # Process points in parallel with progress tracking
    if (verbose) {
      # Process in batches to show progress
      batch_size <- max(1, floor(n_X_init / 10))  # 10 progress updates
      n_batches <- ceiling(n_X_init / batch_size)
      
      for (batch in 1:n_batches) {
        start_idx <- (batch - 1) * batch_size + 1
        end_idx <- min(batch * batch_size, n_X_init)
        batch_indices <- start_idx:end_idx
        
        batch_results <- parallel::parLapply(cl, batch_indices, function(i) {
          sams_trajectory(
            x0 = X_init[i, ],
            Y = Y,
            h = h,
            rho_k = rho_k,
            max_iter = max_iter,
            max_jump = max_jump,
            verbose = FALSE
          )
        })
        
        # Store results
        for (idx in seq_along(batch_indices)) {
          results[[batch_indices[idx]]] <- batch_results[[idx]]
        }
        
        cat(sprintf("Processed points %d-%d of %d (%.1f%% complete)\n", 
                    start_idx, end_idx, n_X_init, 100 * end_idx / n_X_init))
      }
      
      cat(sprintf("All %d initialization points processed successfully.\n", n_X_init))
      
    } else {
      # Process all at once without progress
      results <- parallel::parLapply(cl, 1:n_X_init, function(i) {
        sams_trajectory(
          x0 = X_init[i, ],
          Y = Y,
          h = h,
          rho_k = rho_k,
          max_iter = max_iter,
          max_jump = max_jump,
          verbose = FALSE
        )
      })
    }
    
    parallel::stopCluster(cl)
    
  } else {
    # SERIAL PROCESSING OF DATA POINTS
    for (i in 1:n_X_init) {
      if (verbose && i %% 100 == 0) {
        cat(sprintf("Processing point %d of %d (%.1f%% complete)\n", 
                    i, n_X_init, 100 * i / n_X_init))
      }
      
      results[[i]] <- sams_trajectory(
        x0 = X_init[i, ],
        Y = Y,
        h = h,
        rho_k = rho_k,
        max_iter = max_iter,
        max_jump = max_jump,
        verbose = FALSE
      )
    }
    
    if (verbose) cat(sprintf("All %d initialization points processed successfully.\n", n_X_init))
  }
  
  # Extract final positions from initialization points
  final_positions_init <- t(sapply(results, function(r) r$final_position))
  
  # Merge nearby points into clusters (for initialization points)
  clusters_init <- rep(0, n_X_init)
  cluster_id <- 1
  
  for (i in 1:n_X_init) {
    if (clusters_init[i] == 0) {
      # Start new cluster
      clusters_init[i] <- cluster_id
      
      # Find all points within merge_threshold
      for (j in (i + 1):n_X_init) {
        if (j > n_X_init) break
        dist <- sqrt(sum((final_positions_init[i, ] - final_positions_init[j, ])^2))
        if (dist < merge_threshold) {
          clusters_init[j] <- cluster_id
        }
      }
      
      cluster_id <- cluster_id + 1
    }
  }
  
  # If smart initialization was used, assign remaining points
  if (!is.null(smart_init) && !is.null(remaining_X) && nrow(remaining_X) > 0) {
    if (verbose) cat("\nAssigning remaining", nrow(remaining_X), "points via k-NN...\n")
    
    # Assign remaining points to nearest initialization point's cluster
    remaining_matrix <- as.matrix(remaining_X)
    init_matrix <- as.matrix(X_init)
    
    clusters_remaining <- integer(nrow(remaining_X))
    
    # VECTORIZED: Compute all distances at once for efficiency
    n_remaining <- nrow(remaining_X)
    n_init <- nrow(init_matrix)
    
    # Process in chunks to avoid memory issues
    chunk_size <- min(1000, n_remaining)
    n_chunks <- ceiling(n_remaining / chunk_size)
    
    for (chunk in 1:n_chunks) {
      start_idx <- (chunk - 1) * chunk_size + 1
      end_idx <- min(chunk * chunk_size, n_remaining)
      
      # Compute distance matrix for this chunk: chunk_size × n_init
      chunk_points <- remaining_matrix[start_idx:end_idx, , drop = FALSE]
      
      # Vectorized distance computation
      dist_matrix <- matrix(NA, nrow = nrow(chunk_points), ncol = n_init)
      for (i in 1:n_init) {
        diff <- sweep(chunk_points, 2, init_matrix[i, ])
        dist_matrix[, i] <- sqrt(rowSums(diff^2))
      }
      
      # Find nearest init point for each remaining point
      nearest_init <- apply(dist_matrix, 1, which.min)
      
      # Assign clusters
      clusters_remaining[start_idx:end_idx] <- clusters_init[nearest_init]
      
      if (verbose && chunk %% max(1, floor(n_chunks / 10)) == 0) {
        cat(sprintf("  Assigned %d/%d remaining points (%.1f%% complete)\n", 
                    end_idx, n_remaining, 100 * end_idx / n_remaining))
      }
    }
    
    if (verbose) cat("k-NN assignment complete.\n")
    
    # Combine clusters
    clusters <- c(clusters_init, clusters_remaining)
    
    # Combine final positions (use nearest init final position for remaining points)
    # This gives better cluster centers than just using raw positions
    final_positions_remaining <- matrix(NA, nrow = nrow(remaining_X), ncol = p)
    for (i in 1:nrow(remaining_X)) {
      cluster_id <- clusters_remaining[i]
      # Use the median final position of all init points in this cluster
      cluster_final_pos <- final_positions_init[clusters_init == cluster_id, , drop = FALSE]
      if (nrow(cluster_final_pos) == 1) {
        final_positions_remaining[i, ] <- cluster_final_pos[1, ]
      } else {
        final_positions_remaining[i, ] <- apply(cluster_final_pos, 2, median)
      }
    }
    
    final_positions <- rbind(final_positions_init, final_positions_remaining)
    
    # Update X to be complete
    X <- rbind(X_init, remaining_X)
    n_X <- nrow(X)
    
  } else {
    # No smart init or no remaining points
    clusters <- clusters_init
    final_positions <- final_positions_init
  }
  
  # Compute cluster centers (median of final positions)
  n_clusters <- max(clusters)
  cluster_centers <- matrix(NA, nrow = n_clusters, ncol = p)
  
  for (c in 1:n_clusters) {
    cluster_points <- final_positions[clusters == c, , drop = FALSE]
    if (nrow(cluster_points) == 1) {
      cluster_centers[c, ] <- cluster_points[1, ]
    } else {
      # Use median for each dimension
      cluster_centers[c, ] <- apply(cluster_points, 2, median)
    }
  }
  
  # K-nearest neighbor refinement (optional)
  if (!is.null(knn_refine)) {
    if (verbose) cat("\nPerforming k-NN refinement with k =", knn_refine, "...\n")
    
    # Refine clusters based on k-nearest neighbors
    clusters_refined <- clusters
    X_matrix <- as.matrix(X)
    
    for (i in 1:n_X) {
      # Compute distances to all other points
      dists <- sqrt(rowSums(sweep(X_matrix, 2, X_matrix[i, ])^2))
      dists[i] <- Inf  # Exclude self
      
      # Find k nearest neighbors
      k_actual <- min(knn_refine, n_X - 1)
      nn_indices <- order(dists)[1:k_actual]
      
      # Get cluster assignments of neighbors
      neighbor_clusters <- clusters[nn_indices]
      
      # Assign to most common cluster among neighbors
      cluster_counts <- table(neighbor_clusters)
      clusters_refined[i] <- as.numeric(names(cluster_counts)[which.max(cluster_counts)])
    }
    
    # Update clusters
    clusters <- clusters_refined
    
    # Recompute cluster centers after refinement
    n_clusters <- max(clusters)
    cluster_centers <- matrix(NA, nrow = n_clusters, ncol = p)
    
    for (c in 1:n_clusters) {
      cluster_points <- final_positions[clusters == c, , drop = FALSE]
      if (nrow(cluster_points) == 1) {
        cluster_centers[c, ] <- cluster_points[1, ]
      } else {
        cluster_centers[c, ] <- apply(cluster_points, 2, median)
      }
    }
    
    if (verbose) cat("k-NN refinement complete. Final number of clusters:", n_clusters, "\n")
  }
  
  list(
    clusters = clusters,
    final_positions = final_positions,
    n_clusters = n_clusters,
    cluster_centers = cluster_centers,
    trajectories = results,
    X = X  # Store the clustered points for reference
  )
}

# Example usage
set.seed(123)

# Generate sample data - 1000 total points (500 per cluster)
n_per_cluster <- 1000
data1 <- matrix(rnorm(n_per_cluster * 2, mean = 0, sd = 0.5), ncol = 2)  # 500 × 2
data2 <- matrix(rnorm(n_per_cluster * 2, mean = 3, sd = 0.5), ncol = 2)  # 500 × 2
Y <- rbind(data1, data2)  # 1000 × 2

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






# Example: Hierarchical clustering - multiple levels
set.seed(123)

# Generate sample data
n <- 5000
D = 2
data1 <- matrix(rnorm(D*n, mean = 0, sd = 0.25), ncol = D)
data2 <- matrix(rnorm(D*n, mean = 1.5, sd = 0.5), ncol = D)
data3 <- matrix(rnorm(D*n, mean = -1.5, sd = 0.75), ncol = D)
data4 <- MASS::mvrnorm(n = n, mu = c(2, -2), Sigma =  matrix(c(0.5, -0.35,-0.35, 0.5), nrow = D))
data5 <- MASS::mvrnorm(n = n, mu = c(-1.5, 1.5), Sigma =  matrix(c(0.5, 0.35,0.35, 0.5), nrow = D))
Y <- rbind(data1, data2, data3,data4,data5)

# Step 0: Initial clustering
cat("=== Step 0: Initial Clustering ===\n")
result <- sams_cluster(Y, 
                       rho_k = 0.001, 
                       max_iter = 50, 
                       max_jump = 0.01, 
                       merge_threshold = 0.1,
                       bandwidth_subsample = 0.001,  # 1% subsample
                       knn_bandwidth = 50,         # k-NN within subsample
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
                        bandwidth_subsample = 0.001,  # 1% subsample
                        knn_bandwidth = 50,         # k-NN within subsample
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
                        bandwidth_subsample = 0.001,  # 1% subsample
                        knn_bandwidth = 50,         # k-NN within subsample
                        merge_threshold = 1,
                        use_parallel = TRUE,
                        #knn_refine = 10,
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







# Example: Hierarchical clustering - generalized for arbitrary dimensions

# Helper function for visualization
plot_clusters <- function(Y, clusters, centers = NULL, title = "Clustering Results", D = ncol(Y)) {
  n_clusters <- max(clusters)
  colors <- clusters + 1
  
  if (D == 1) {
    # 1D: Plot as points on a line with jitter
    plot(Y[, 1], jitter(rep(0, nrow(Y)), amount = 0.1), 
         col = colors, pch = 19, cex = 0.5,
         main = title, xlab = "X1", ylab = "", yaxt = "n")
    if (!is.null(centers)) {
      points(centers[, 1], rep(0, nrow(centers)), 
             col = 2:(n_clusters + 1), pch = 8, cex = 3, lwd = 3)
    }
    
  } else if (D == 2) {
    # 2D: Standard scatter plot
    plot(Y[, 1], Y[, 2], col = colors, pch = 19, cex = 0.5,
         main = title, xlab = "X1", ylab = "X2")
    if (!is.null(centers)) {
      points(centers[, 1], centers[, 2], 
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
      plot(Y[, 1], Y[, 2], col = colors, pch = 19, cex = 0.5,
           main = paste(title, "(X1 vs X2 projection)"), 
           xlab = "X1", ylab = "X2")
      if (!is.null(centers)) {
        points(centers[, 1], centers[, 2], 
               col = 2:(n_clusters + 1), pch = 8, cex = 3, lwd = 3)
      }
    }
    
  } else {
    # High-D: Show pairwise plots for first few dimensions
    n_show <- min(3, D)
    
    if (n_show == 3) {
      par(mfrow = c(2, 2))
      # X1 vs X2
      plot(Y[, 1], Y[, 2], col = colors, pch = 19, cex = 0.3,
           main = paste(title, "\n(X1 vs X2)"), xlab = "X1", ylab = "X2")
      if (!is.null(centers)) {
        points(centers[, 1], centers[, 2], 
               col = 2:(n_clusters + 1), pch = 8, cex = 2, lwd = 2)
      }
      
      # X1 vs X3
      plot(Y[, 1], Y[, 3], col = colors, pch = 19, cex = 0.3,
           main = "(X1 vs X3)", xlab = "X1", ylab = "X3")
      if (!is.null(centers)) {
        points(centers[, 1], centers[, 3], 
               col = 2:(n_clusters + 1), pch = 8, cex = 2, lwd = 2)
      }
      
      # X2 vs X3
      plot(Y[, 2], Y[, 3], col = colors, pch = 19, cex = 0.3,
           main = "(X2 vs X3)", xlab = "X2", ylab = "X3")
      if (!is.null(centers)) {
        points(centers[, 2], centers[, 3], 
               col = 2:(n_clusters + 1), pch = 8, cex = 2, lwd = 2)
      }
      
      # PCA projection (if more than 3 dimensions)
      if (D > 3) {
        pca <- prcomp(Y, scale. = TRUE)
        Y_pca <- pca$x[, 1:2]
        plot(Y_pca[, 1], Y_pca[, 2], col = colors, pch = 19, cex = 0.3,
             main = paste("(PCA: PC1 vs PC2)\nD =", D), 
             xlab = "PC1", ylab = "PC2")
        if (!is.null(centers)) {
          centers_pca <- predict(pca, centers)[, 1:2]
          points(centers_pca[, 1], centers_pca[, 2], 
                 col = 2:(n_clusters + 1), pch = 8, cex = 2, lwd = 2)
        }
      }
      
      par(mfrow = c(1, 1))
    }
  }
}

set.seed(123)

# PARAMETERS: Adjust these
n_per_cluster <- 1000  # Points per cluster
D <- 4                  # Dimension (try 1, 2, 3, 5, 10, etc.)
n_clusters_true <- 5    # Number of true clusters

cat(sprintf("Generating %d clusters in %d dimensions (%d points total)\n\n", 
            n_clusters_true, D, n_per_cluster * n_clusters_true))

# Generate data with multiple clusters
Y_list <- list()
cluster_centers <- matrix(rnorm(n_clusters_true * D, mean = 0, sd = 6), 
                          ncol = D)  # Random cluster centers

cluster_centers = matrix(0,n_clusters_true ,D)
cluster_centers[,1] = 3*c(0:c(n_clusters_true-1))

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