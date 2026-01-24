"""
Main SAMS algorithm functions.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Callable, List, Literal
import multiprocessing

from .kernels import compute_Ak, compute_Bk, kesten_gain

# Try to import joblib for efficient parallel processing
try:
    from joblib import Parallel, delayed
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False


@dataclass
class TrajectoryResult:
    """Result of a single SAMS trajectory."""
    final_position: np.ndarray
    trajectory: np.ndarray
    iterations: int


@dataclass
class SAMSResult:
    """Result of SAMS clustering."""
    clusters: np.ndarray
    final_positions: np.ndarray
    n_clusters: int
    cluster_centers: np.ndarray
    trajectories: List[TrajectoryResult]
    X: np.ndarray


def sams_trajectory(
    x0: np.ndarray,
    Y: np.ndarray,
    h: np.ndarray,
    rho_k: float = 0.01,
    max_iter: int = 100,
    eta_0: float = 0.001,
    eta_1: float = 1e50,
    gamma_0: float = 1.0,
    alpha_gamma: float = 0.51,
    beta_k_func: Optional[Callable[[int], float]] = None,
    stopping_rule: Literal["gradient", "none"] = "gradient",
    epsilon: Optional[float] = None,
    max_jump: Optional[float] = None,
    verbose: bool = False
) -> TrajectoryResult:
    """
    SAMS Algorithm for a Single Trajectory.

    Runs the Stochastic Approximation Mean-Shift algorithm starting from a
    single initial point, following the density gradient to find a local mode.

    Parameters
    ----------
    x0 : np.ndarray
        Initial starting position (p,).
    Y : np.ndarray
        The reference data (n x p).
    h : np.ndarray
        Bandwidths for each point in Y (n,).
    rho_k : float
        Subsampling fraction (default 0.01).
    max_iter : int
        Maximum number of iterations (default 100).
    eta_0 : float
        Lower bound for b_k (default 0.001).
    eta_1 : float
        Upper bound for b_k (default 1e50).
    gamma_0 : float
        Initial gain coefficient (default 1).
    alpha_gamma : float
        Decay rate for gain (default 0.51).
    beta_k_func : Callable or None
        Returns beta_k for iteration k (default 1/k^0.51).
    stopping_rule : str
        Either "gradient" or "none" (default "gradient").
    epsilon : float or None
        Stopping threshold for gradient rule.
    max_jump : float or None
        Maximum allowed step size per iteration.
    verbose : bool
        Print progress information (default False).

    Returns
    -------
    TrajectoryResult
        Contains final_position, trajectory matrix, and iterations count.
    """
    if beta_k_func is None:
        beta_k_func = lambda k: 1 / (k ** 0.51)

    n = Y.shape[0]
    p = Y.shape[1]

    # Initialize
    x_k = x0.copy()
    b_k = (eta_0 + eta_1) / 2  # b_0 initialization
    trajectory = np.full((max_iter + 1, p), np.nan)
    trajectory[0] = x0

    # For Kesten's procedure
    A_prev = None
    s_k = 1

    # For stopping rule
    if stopping_rule == "gradient":
        if epsilon is None:
            # Compute initial gradient for all points to set epsilon
            pi_full = np.ones(n)
            A_initial = compute_Ak(x0, Y, h, pi_full)
            epsilon = np.quantile(np.abs(A_initial), 0.05)
        a_k = np.zeros(p)

    final_k = max_iter
    for k in range(1, max_iter + 1):
        # Generate two independent subsamples
        n_k = max(1, int(rho_k * n))

        # Subsample for A_k
        idx_A = np.random.choice(n, n_k, replace=False)
        Y_subsample_A = Y[idx_A]
        h_A = h[idx_A]
        pi_A = np.full(n_k, n_k / n)  # Equal probability sampling

        # Subsample for B_k
        idx_B = np.random.choice(n, n_k, replace=False)
        Y_subsample_B = Y[idx_B]
        h_B = h[idx_B]
        pi_B = np.full(n_k, n_k / n)

        # Compute A_{k+1}(x_k) and B_{k+1}(x_k)
        A_k = compute_Ak(x_k, Y_subsample_A, h_A, pi_A)
        B_k = compute_Bk(x_k, Y_subsample_B, h_B, pi_B)

        # Update b_k (Equations 4-5)
        beta_k = beta_k_func(k)
        b_k = b_k + beta_k * (B_k - b_k)
        b_k_eta = np.clip(b_k, eta_0, eta_1)  # Equation 4

        # Compute gain coefficient
        if A_prev is None:
            gamma_k = gamma_0
        else:
            gamma_k, s_k = kesten_gain(k, A_k, A_prev, s_k, gamma_0, alpha_gamma)

        A_prev = A_k

        # Update x_k (Equation 3)
        x_k_old = x_k.copy()
        x_k = x_k - gamma_k * (A_k / b_k_eta)

        # Bound the size of the jump if max_jump is specified
        if max_jump is not None:
            jump_size = np.linalg.norm(x_k - x_k_old)
            if jump_size > max_jump:
                delta = max_jump / jump_size
                x_k = x_k_old + delta * (x_k - x_k_old)
                if verbose:
                    print(f"Jump bounded at iteration {k}: "
                          f"original = {jump_size:.4f}, bounded = {delta * jump_size:.4f}")

        trajectory[k] = x_k

        # Check stopping rule
        if stopping_rule == "gradient":
            phi_k = 1 / (k ** 0.75)
            a_k = a_k + phi_k * (A_k - a_k)

            if np.max(np.abs(a_k)) < epsilon:
                if verbose:
                    print(f"Converged at iteration {k}")
                trajectory = trajectory[:k + 1]
                final_k = k
                break

    return TrajectoryResult(
        final_position=x_k,
        trajectory=trajectory if final_k == max_iter else trajectory[:final_k + 1],
        iterations=final_k
    )


def _run_single_trajectory(i, x0, Y, h, rho_k, max_iter, max_jump):
    """Helper function for parallel processing."""
    return i, sams_trajectory(
        x0=x0,
        Y=Y,
        h=h,
        rho_k=rho_k,
        max_iter=max_iter,
        max_jump=max_jump,
        verbose=False
    )


def _run_trajectory_batch(indices, X_init, Y, h, rho_k, max_iter, max_jump):
    """Process a batch of trajectories - reduces parallel overhead."""
    results = []
    for i in indices:
        result = sams_trajectory(
            x0=X_init[i],
            Y=Y,
            h=h,
            rho_k=rho_k,
            max_iter=max_iter,
            max_jump=max_jump,
            verbose=False
        )
        results.append((i, result))
    return results


def sams_cluster(
    Y: np.ndarray,
    X: Optional[np.ndarray] = None,
    h: Optional[np.ndarray] = None,
    rho_k: float = 0.01,
    max_iter: int = 100,
    merge_threshold: float = 0.1,
    alpha_1: Optional[float] = None,
    alpha_2: float = 0.5,
    max_jump: Optional[float] = None,
    use_parallel: bool = False,
    n_cores: Optional[int] = None,
    knn_refine: Optional[int] = None,
    knn_bandwidth: Optional[int] = None,
    bandwidth_subsample: Optional[float] = None,
    smart_init: Optional[float] = None,
    smart_init_method: Literal["kmeans++", "random", "grid"] = "kmeans++",
    verbose: bool = False
) -> SAMSResult:
    """
    SAMS Clustering Algorithm.

    Performs density-based clustering using the Stochastic Approximation
    Mean-Shift algorithm. Each point follows the density gradient to find
    its local mode, and points converging to the same mode are grouped together.

    Parameters
    ----------
    Y : np.ndarray
        The data to cluster (n x p).
    X : np.ndarray or None
        Points to cluster. If None, uses Y.
    h : np.ndarray or None
        Bandwidths. If None, computed adaptively.
    rho_k : float
        Subsampling fraction (default 0.01).
    max_iter : int
        Maximum iterations per trajectory (default 100).
    merge_threshold : float
        Distance threshold for merging modes (default 0.1).
    alpha_1 : float or None
        Pilot bandwidth parameter.
    alpha_2 : float
        Adaptive bandwidth exponent (default 0.5).
    max_jump : float or None
        Maximum step size per iteration.
    use_parallel : bool
        Use parallel processing (default False).
    n_cores : int or None
        Number of cores for parallel processing.
    knn_refine : int or None
        Number of neighbors for k-NN refinement.
    knn_bandwidth : int or None
        Use k-NN for bandwidth estimation.
    bandwidth_subsample : float or None
        Subsample fraction for bandwidth calculation.
    smart_init : float or None
        Fraction or number of initialization points.
    smart_init_method : str
        One of "kmeans++", "random", or "grid".
    verbose : bool
        Print progress information (default False).

    Returns
    -------
    SAMSResult
        Contains clusters, final_positions, n_clusters, cluster_centers,
        trajectories, and X.
    """
    # If X is not provided, cluster all points in Y
    if X is None:
        X = Y.copy()

    n_Y = Y.shape[0]
    n_X = X.shape[0]
    p = Y.shape[1]

    # Smart initialization: select representative points to cluster
    X_init = X.copy()
    remaining_X = None
    init_indices = None

    if smart_init is not None:
        if verbose:
            print("\n=== Smart Initialization ===")

        # Determine number of initialization points
        if smart_init < 1:
            n_init = max(10, int(smart_init * n_X))
        else:
            n_init = min(int(smart_init), n_X)

        if verbose:
            print(f"Selecting {n_init} initialization points from {n_X} total points")

        if smart_init_method == "kmeans++":
            # k-means++ style initialization: spread out points
            if verbose:
                print("Using k-means++ style initialization...")

            init_mask = np.zeros(n_X, dtype=bool)

            # First point: random
            first_idx = np.random.randint(n_X)
            init_mask[first_idx] = True

            # Remaining points: weighted by distance to nearest selected point
            min_dists = np.full(n_X, np.inf)

            for i in range(1, n_init):
                # Update minimum distances to selected points
                last_selected = np.where(init_mask)[0][-1]
                dists_to_last = np.linalg.norm(X - X[last_selected], axis=1)
                min_dists = np.minimum(min_dists, dists_to_last)
                min_dists[init_mask] = 0

                # Select next point with probability proportional to squared distance
                probs = min_dists ** 2
                probs = probs / probs.sum()
                next_idx = np.random.choice(n_X, p=probs)
                init_mask[next_idx] = True

                if verbose and (i + 1) % max(1, n_init // 10) == 0:
                    print(f"  Selected {i + 1}/{n_init} initialization points")

            init_indices = np.where(init_mask)[0]
            X_init = X[init_indices]
            remaining_X = X[~init_mask]

        elif smart_init_method == "random":
            if verbose:
                print("Using random sampling initialization...")
            init_indices = np.random.choice(n_X, n_init, replace=False)
            remaining_indices = np.setdiff1d(np.arange(n_X), init_indices)
            X_init = X[init_indices]
            remaining_X = X[remaining_indices]

        elif smart_init_method == "grid":
            if verbose:
                print("Using grid-based initialization...")

            if p <= 3:
                n_per_dim = int(np.ceil(n_init ** (1 / p)))

                grid_points = []
                for dim in range(p):
                    dim_range = (X[:, dim].min(), X[:, dim].max())
                    grid_points.append(np.linspace(dim_range[0], dim_range[1], n_per_dim))

                grid = np.array(np.meshgrid(*grid_points)).T.reshape(-1, p)

                # Find nearest data points to grid points
                init_indices_list = []
                for gp in grid[:n_init]:
                    dists = np.linalg.norm(X - gp, axis=1)
                    init_indices_list.append(np.argmin(dists))

                init_indices = np.unique(init_indices_list)
                remaining_indices = np.setdiff1d(np.arange(n_X), init_indices)
                X_init = X[init_indices]
                remaining_X = X[remaining_indices]
            else:
                if verbose:
                    print("  Dimension too high for grid, using random sampling")
                init_indices = np.random.choice(n_X, n_init, replace=False)
                remaining_indices = np.setdiff1d(np.arange(n_X), init_indices)
                X_init = X[init_indices]
                remaining_X = X[remaining_indices]

        if verbose:
            print(f"Selected {len(X_init)} initialization points")
            if remaining_X is not None:
                print(f"Remaining {len(remaining_X)} points will be assigned via k-NN\n")

    # Compute adaptive bandwidths based on Y if not provided
    if h is None:
        if alpha_1 is None:
            alpha_1 = np.std(Y) * (n_Y ** (-1 / (p + 4)))

        print("Computing adaptive bandwidths...")

        # Determine if we should use subsampling for bandwidth calculation
        Y_bandwidth = Y
        n_bandwidth = n_Y
        subsample_indices = None

        if bandwidth_subsample is not None:
            if bandwidth_subsample < 1:
                n_bandwidth = max(100, int(bandwidth_subsample * n_Y))
            else:
                n_bandwidth = min(int(bandwidth_subsample), n_Y)

            if n_bandwidth < n_Y:
                if verbose:
                    print(f"Using subsample of {n_bandwidth} points "
                          f"({100 * n_bandwidth / n_Y:.1f}%) for bandwidth calculation")

                subsample_indices = np.random.choice(n_Y, n_bandwidth, replace=False)
                Y_bandwidth = Y[subsample_indices]

        # Pilot density estimate
        h_pilot = alpha_1
        f_pilot_subsample = np.zeros(n_bandwidth)

        if knn_bandwidth is not None:
            # FAST APPROXIMATION: Use k-nearest neighbors only
            print(f"Using k-NN approximation with k = {knn_bandwidth} neighbors (fast method)")

            k_actual = min(knn_bandwidth, n_bandwidth - 1)

            for i in range(n_bandwidth):
                diff_matrix = Y_bandwidth - Y_bandwidth[i]
                sq_distances = np.sum(diff_matrix ** 2, axis=1)
                sq_distances[i] = np.inf
                nn_indices = np.argsort(sq_distances)[:k_actual]
                nn_sq_dist = sq_distances[nn_indices] / (h_pilot ** 2)
                kernel_vals = np.exp(-nn_sq_dist / 2) / ((2 * np.pi) ** (p / 2))
                f_pilot_subsample[i] = np.sum(kernel_vals)

                if verbose and (i + 1) % max(1, n_bandwidth // 10) == 0:
                    print(f"  Bandwidth computation: {100 * (i + 1) / n_bandwidth:.1f}% complete")

            f_pilot_subsample = f_pilot_subsample / k_actual

        else:
            # EXACT METHOD: Use all points in subsample
            chunk_size = min(1000, n_bandwidth)
            n_chunks = int(np.ceil(n_bandwidth / chunk_size))

            for chunk in range(n_chunks):
                start_idx = chunk * chunk_size
                end_idx = min((chunk + 1) * chunk_size, n_bandwidth)

                for i in range(start_idx, end_idx):
                    diff_matrix = Y_bandwidth - Y_bandwidth[i]
                    sq_distances = np.sum(diff_matrix ** 2, axis=1) / (h_pilot ** 2)
                    kernel_vals = np.exp(-sq_distances / 2) / ((2 * np.pi) ** (p / 2))
                    kernel_vals[i] = 0
                    f_pilot_subsample[i] = np.sum(kernel_vals)

                if verbose and (chunk + 1) % max(1, n_chunks // 10) == 0:
                    print(f"  Bandwidth computation: {100 * (chunk + 1) / n_chunks:.1f}% complete")

            f_pilot_subsample = f_pilot_subsample / (n_bandwidth - 1)

        # Extrapolate bandwidths to all points in Y
        if subsample_indices is not None:
            if verbose:
                print(f"Extrapolating bandwidths to all {n_Y} points...")

            # For each point in Y, estimate density using k-NN to subsample
            f_pilot = np.zeros(n_Y)
            k_extrap = min(20, n_bandwidth)

            for i in range(n_Y):
                dists_sq = np.sum((Y_bandwidth - Y[i]) ** 2, axis=1)
                nn_indices = np.argsort(dists_sq)[:k_extrap]
                f_pilot[i] = np.mean(f_pilot_subsample[nn_indices])

            if verbose:
                print("Extrapolation complete.")
        else:
            f_pilot = f_pilot_subsample

        # Adaptive bandwidth
        beta_hat = np.exp(np.mean(np.log(f_pilot + 1e-10)))
        lambda_i = (beta_hat / (f_pilot + 1e-10)) ** alpha_2
        h = lambda_i * alpha_1

        print("Bandwidth computation complete.")

    # Run SAMS for each data point in X_init
    if verbose:
        if len(X_init) == n_Y:
            print(f"Clustering all {len(X_init)} points...")
        else:
            print(f"Clustering {len(X_init)} initialization points "
                  f"using {n_Y} reference points...")

    results = [None] * len(X_init)
    n_X_init = len(X_init)

    if use_parallel:
        if n_cores is None:
            n_cores = max(1, multiprocessing.cpu_count() - 1)

        if HAS_JOBLIB:
            # Use batch processing to reduce parallel overhead
            # Each worker processes multiple trajectories
            batch_size = max(10, n_X_init // (n_cores * 2))
            batches = [
                list(range(i, min(i + batch_size, n_X_init)))
                for i in range(0, n_X_init, batch_size)
            ]

            print(f"Processing {n_X_init} points in {len(batches)} batches "
                  f"with {n_cores} cores (joblib)...")

            # Use joblib with batch processing
            batch_results = Parallel(n_jobs=n_cores, prefer="processes", verbose=0)(
                delayed(_run_trajectory_batch)(batch, X_init, Y, h, rho_k, max_iter, max_jump)
                for batch in batches
            )

            # Unpack batch results
            for batch_result in batch_results:
                for idx, result in batch_result:
                    results[idx] = result

            print(f"All {n_X_init} initialization points processed successfully.")
        else:
            # Fallback: serial with progress
            print(f"Processing points serially (install joblib for parallel)...")

            for i in range(n_X_init):
                results[i] = sams_trajectory(
                    x0=X_init[i], Y=Y, h=h, rho_k=rho_k,
                    max_iter=max_iter, max_jump=max_jump, verbose=False
                )

                if verbose and (i + 1) % max(1, n_X_init // 10) == 0:
                    print(f"Processed {i + 1}/{n_X_init} points "
                          f"({100 * (i + 1) / n_X_init:.1f}% complete)")

            print(f"All {n_X_init} initialization points processed successfully.")

    else:
        # SERIAL PROCESSING
        for i in range(n_X_init):
            if verbose and (i + 1) % 100 == 0:
                print(f"Processing point {i + 1} of {n_X_init} "
                      f"({100 * (i + 1) / n_X_init:.1f}% complete)")

            results[i] = sams_trajectory(
                x0=X_init[i],
                Y=Y,
                h=h,
                rho_k=rho_k,
                max_iter=max_iter,
                max_jump=max_jump,
                verbose=False
            )

        if verbose:
            print(f"All {n_X_init} initialization points processed successfully.")

    # Extract final positions from initialization points
    final_positions_init = np.array([r.final_position for r in results])

    # Merge nearby points into clusters (for initialization points)
    clusters_init = np.zeros(n_X_init, dtype=int)
    cluster_id = 1

    for i in range(n_X_init):
        if clusters_init[i] == 0:
            # Start new cluster
            clusters_init[i] = cluster_id

            # Find all points within merge_threshold
            for j in range(i + 1, n_X_init):
                dist = np.linalg.norm(final_positions_init[i] - final_positions_init[j])
                if dist < merge_threshold:
                    clusters_init[j] = cluster_id

            cluster_id += 1

    # If smart initialization was used, assign remaining points
    if smart_init is not None and remaining_X is not None and len(remaining_X) > 0:
        if verbose:
            print(f"\nAssigning remaining {len(remaining_X)} points via k-NN...")

        n_remaining = len(remaining_X)
        clusters_remaining = np.zeros(n_remaining, dtype=int)

        # Process in chunks to avoid memory issues
        chunk_size = min(1000, n_remaining)
        n_chunks = int(np.ceil(n_remaining / chunk_size))

        for chunk in range(n_chunks):
            start_idx = chunk * chunk_size
            end_idx = min((chunk + 1) * chunk_size, n_remaining)

            chunk_points = remaining_X[start_idx:end_idx]

            # Compute distances to all init points
            # Using broadcasting: (chunk_size, 1, p) - (1, n_init, p)
            dists = np.linalg.norm(
                chunk_points[:, np.newaxis, :] - X_init[np.newaxis, :, :],
                axis=2
            )

            # Find nearest init point for each remaining point
            nearest_init = np.argmin(dists, axis=1)
            clusters_remaining[start_idx:end_idx] = clusters_init[nearest_init]

            if verbose and (chunk + 1) % max(1, n_chunks // 10) == 0:
                print(f"  Assigned {end_idx}/{n_remaining} remaining points "
                      f"({100 * end_idx / n_remaining:.1f}% complete)")

        if verbose:
            print("k-NN assignment complete.")

        # Combine clusters
        clusters = np.concatenate([clusters_init, clusters_remaining])

        # Combine final positions
        final_positions_remaining = np.zeros((n_remaining, p))
        for i in range(n_remaining):
            cluster_id = clusters_remaining[i]
            cluster_mask = clusters_init == cluster_id
            cluster_final_pos = final_positions_init[cluster_mask]
            if len(cluster_final_pos) == 1:
                final_positions_remaining[i] = cluster_final_pos[0]
            else:
                final_positions_remaining[i] = np.median(cluster_final_pos, axis=0)

        final_positions = np.vstack([final_positions_init, final_positions_remaining])

        # Update X to be complete
        X = np.vstack([X_init, remaining_X])

    else:
        clusters = clusters_init
        final_positions = final_positions_init

    # Compute cluster centers (median of final positions)
    n_clusters = int(clusters.max())
    cluster_centers = np.zeros((n_clusters, p))

    for c in range(1, n_clusters + 1):
        cluster_points = final_positions[clusters == c]
        if len(cluster_points) == 1:
            cluster_centers[c - 1] = cluster_points[0]
        else:
            cluster_centers[c - 1] = np.median(cluster_points, axis=0)

    # K-nearest neighbor refinement (optional)
    if knn_refine is not None:
        if verbose:
            print(f"\nPerforming k-NN refinement with k = {knn_refine}...")

        clusters_refined = clusters.copy()
        n_X_total = len(X)

        for i in range(n_X_total):
            dists = np.linalg.norm(X - X[i], axis=1)
            dists[i] = np.inf

            k_actual = min(knn_refine, n_X_total - 1)
            nn_indices = np.argsort(dists)[:k_actual]

            neighbor_clusters = clusters[nn_indices]
            unique, counts = np.unique(neighbor_clusters, return_counts=True)
            clusters_refined[i] = unique[np.argmax(counts)]

        clusters = clusters_refined

        # Recompute cluster centers after refinement
        n_clusters = int(clusters.max())
        cluster_centers = np.zeros((n_clusters, p))

        for c in range(1, n_clusters + 1):
            cluster_points = final_positions[clusters == c]
            if len(cluster_points) == 1:
                cluster_centers[c - 1] = cluster_points[0]
            else:
                cluster_centers[c - 1] = np.median(cluster_points, axis=0)

        if verbose:
            print(f"k-NN refinement complete. Final number of clusters: {n_clusters}")

    return SAMSResult(
        clusters=clusters,
        final_positions=final_positions,
        n_clusters=n_clusters,
        cluster_centers=cluster_centers,
        trajectories=results,
        X=X
    )
