"""
Plotting helper functions for SAMS clustering results.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from typing import Optional, Literal
from sklearn.decomposition import PCA

from .sams import SAMSResult


def plot_clusters(
    Y: np.ndarray,
    clusters: np.ndarray,
    centers: Optional[np.ndarray] = None,
    title: str = "Clustering Results",
    D: Optional[int] = None,
    ax: Optional[plt.Axes] = None,
    figsize: tuple = (10, 8),
    point_size: float = 10,
    center_size: float = 200,
    alpha: float = 0.6,
    cmap: str = "tab10"
) -> Optional[plt.Figure]:
    """
    Plot SAMS Clustering Results.

    Visualizes clustering results with automatic handling of different
    dimensionalities. For 1D data, shows points on a line. For 2D data,
    creates a scatter plot. For 3D data, uses 3D scatter. For higher
    dimensions, shows pairwise projections and PCA.

    Parameters
    ----------
    Y : np.ndarray
        The data that was clustered (n x p).
    clusters : np.ndarray
        Cluster assignments from sams_cluster.
    centers : np.ndarray or None
        Cluster centers to overlay.
    title : str
        Plot title (default "Clustering Results").
    D : int or None
        Dimension of data. If None, inferred from Y.shape[1].
    ax : plt.Axes or None
        Matplotlib axes to plot on. If None, creates new figure.
    figsize : tuple
        Figure size (default (10, 8)).
    point_size : float
        Size of data points.
    center_size : float
        Size of center markers.
    alpha : float
        Transparency of points.
    cmap : str
        Colormap name.

    Returns
    -------
    plt.Figure or None
        The figure object if a new figure was created, None otherwise.
    """
    if D is None:
        D = Y.shape[1]

    n_clusters = int(clusters.max())
    colors = plt.cm.get_cmap(cmap)(np.linspace(0, 1, max(n_clusters, 10)))

    fig = None

    if D == 1:
        # 1D: Plot as points on a line with jitter
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)

        jitter = np.random.uniform(-0.1, 0.1, len(Y))
        for c in range(1, n_clusters + 1):
            mask = clusters == c
            ax.scatter(Y[mask, 0], jitter[mask], c=[colors[c - 1]], s=point_size,
                       alpha=alpha, label=f"Cluster {c}")

        if centers is not None:
            for c in range(n_clusters):
                ax.scatter(centers[c, 0], 0, c=[colors[c]], s=center_size,
                           marker="*", edgecolors="black", linewidths=1.5)

        ax.set_xlabel("X1")
        ax.set_yticks([])
        ax.set_title(title)
        ax.legend()

    elif D == 2:
        # 2D: Standard scatter plot
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)

        for c in range(1, n_clusters + 1):
            mask = clusters == c
            ax.scatter(Y[mask, 0], Y[mask, 1], c=[colors[c - 1]], s=point_size,
                       alpha=alpha, label=f"Cluster {c}")

        if centers is not None:
            for c in range(n_clusters):
                ax.scatter(centers[c, 0], centers[c, 1], c=[colors[c]], s=center_size,
                           marker="*", edgecolors="black", linewidths=1.5)

        ax.set_xlabel("X1")
        ax.set_ylabel("X2")
        ax.set_title(title)
        ax.legend()

    elif D == 3:
        # 3D: Use 3D scatter plot
        if ax is None:
            fig = plt.figure(figsize=figsize)
            ax = fig.add_subplot(111, projection="3d")

        for c in range(1, n_clusters + 1):
            mask = clusters == c
            ax.scatter(Y[mask, 0], Y[mask, 1], Y[mask, 2], c=[colors[c - 1]],
                       s=point_size, alpha=alpha, label=f"Cluster {c}")

        if centers is not None:
            for c in range(n_clusters):
                ax.scatter(centers[c, 0], centers[c, 1], centers[c, 2],
                           c=[colors[c]], s=center_size, marker="*",
                           edgecolors="black", linewidths=1.5)

        ax.set_xlabel("X1")
        ax.set_ylabel("X2")
        ax.set_zlabel("X3")
        ax.set_title(title)
        ax.legend()

    else:
        # High-D: Show pairwise plots for first few dimensions + PCA
        fig, axes = plt.subplots(2, 2, figsize=figsize)

        # X1 vs X2
        ax = axes[0, 0]
        for c in range(1, n_clusters + 1):
            mask = clusters == c
            ax.scatter(Y[mask, 0], Y[mask, 1], c=[colors[c - 1]], s=point_size * 0.5,
                       alpha=alpha, label=f"Cluster {c}")
        if centers is not None:
            for c in range(n_clusters):
                ax.scatter(centers[c, 0], centers[c, 1], c=[colors[c]], s=center_size * 0.5,
                           marker="*", edgecolors="black", linewidths=1)
        ax.set_xlabel("X1")
        ax.set_ylabel("X2")
        ax.set_title(f"{title}\n(X1 vs X2)")

        # X1 vs X3
        ax = axes[0, 1]
        for c in range(1, n_clusters + 1):
            mask = clusters == c
            ax.scatter(Y[mask, 0], Y[mask, 2], c=[colors[c - 1]], s=point_size * 0.5,
                       alpha=alpha)
        if centers is not None:
            for c in range(n_clusters):
                ax.scatter(centers[c, 0], centers[c, 2], c=[colors[c]], s=center_size * 0.5,
                           marker="*", edgecolors="black", linewidths=1)
        ax.set_xlabel("X1")
        ax.set_ylabel("X3")
        ax.set_title("(X1 vs X3)")

        # X2 vs X3
        ax = axes[1, 0]
        for c in range(1, n_clusters + 1):
            mask = clusters == c
            ax.scatter(Y[mask, 1], Y[mask, 2], c=[colors[c - 1]], s=point_size * 0.5,
                       alpha=alpha)
        if centers is not None:
            for c in range(n_clusters):
                ax.scatter(centers[c, 1], centers[c, 2], c=[colors[c]], s=center_size * 0.5,
                           marker="*", edgecolors="black", linewidths=1)
        ax.set_xlabel("X2")
        ax.set_ylabel("X3")
        ax.set_title("(X2 vs X3)")

        # PCA projection
        ax = axes[1, 1]
        pca = PCA(n_components=2)
        Y_pca = pca.fit_transform(Y)
        for c in range(1, n_clusters + 1):
            mask = clusters == c
            ax.scatter(Y_pca[mask, 0], Y_pca[mask, 1], c=[colors[c - 1]],
                       s=point_size * 0.5, alpha=alpha)
        if centers is not None:
            centers_pca = pca.transform(centers)
            for c in range(n_clusters):
                ax.scatter(centers_pca[c, 0], centers_pca[c, 1], c=[colors[c]],
                           s=center_size * 0.5, marker="*", edgecolors="black", linewidths=1)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title(f"(PCA: PC1 vs PC2)\nD = {D}")

        plt.tight_layout()

    return fig


def plot_trajectories(
    result: SAMSResult,
    n_trajectories: int = 100,
    sample_method: Literal["random", "stratified"] = "stratified",
    show_points: bool = True,
    show_centers: bool = True,
    line_alpha: float = 0.5,
    title: str = "SAMS Trajectory Convergence",
    figsize: tuple = (10, 8),
    ax: Optional[plt.Axes] = None,
    cmap: str = "tab10"
) -> Optional[plt.Figure]:
    """
    Plot SAMS Trajectories.

    Visualizes the trajectories of points as they converge to cluster modes
    during the SAMS algorithm. This demonstrates the convergence behavior
    of the stochastic approximation process.

    Parameters
    ----------
    result : SAMSResult
        The result object from sams_cluster.
    n_trajectories : int
        Number of trajectories to plot. Default is 100.
    sample_method : str
        How to select trajectories: "random" or "stratified". Default is "stratified".
    show_points : bool
        Whether to show the original data points in the background. Default is True.
    show_centers : bool
        Whether to show cluster centers. Default is True.
    line_alpha : float
        Transparency for trajectory lines (0-1). Default is 0.5.
    title : str
        Plot title. Default is "SAMS Trajectory Convergence".
    figsize : tuple
        Figure size.
    ax : plt.Axes or None
        Matplotlib axes to plot on. If None, creates new figure.
    cmap : str
        Colormap name.

    Returns
    -------
    plt.Figure or None
        The figure object if a new figure was created, None otherwise.
    """
    if result.trajectories is None:
        raise ValueError("Result must contain 'trajectories'. Ensure sams_cluster was called.")
    if result.clusters is None:
        raise ValueError("Result must contain 'clusters'.")
    if result.X is None:
        raise ValueError("Result must contain 'X' (the clustered points).")

    X = result.X
    n = X.shape[0]
    p = X.shape[1]
    trajectories = result.trajectories
    clusters = result.clusters

    # Only handle 2D for now
    if p != 2:
        raise ValueError("plot_trajectories currently only supports 2D data.")

    # Handle smart initialization case where trajectories may be fewer than points
    n_traj_available = len(trajectories)

    # Select which trajectories to plot
    if n_trajectories is None or n_trajectories >= n_traj_available:
        traj_indices = list(range(n_traj_available))
    else:
        if sample_method == "stratified":
            clusters_with_traj = clusters[:n_traj_available]
            unique_clusters = np.unique(clusters_with_traj)
            n_per_cluster = max(1, n_trajectories // len(unique_clusters))

            traj_indices = []
            for cl in unique_clusters:
                cl_indices = np.where(clusters_with_traj == cl)[0]
                n_sample = min(n_per_cluster, len(cl_indices))
                traj_indices.extend(np.random.choice(cl_indices, n_sample, replace=False))

            # If we need more, add randomly
            if len(traj_indices) < n_trajectories:
                remaining = list(set(range(n_traj_available)) - set(traj_indices))
                n_more = min(n_trajectories - len(traj_indices), len(remaining))
                if n_more > 0:
                    traj_indices.extend(np.random.choice(remaining, n_more, replace=False))
        else:
            traj_indices = list(np.random.choice(n_traj_available, n_trajectories, replace=False))

    # Define colors for clusters
    n_clusters = int(clusters.max())
    colors = plt.cm.get_cmap(cmap)(np.linspace(0, 1, max(n_clusters, 10)))

    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    # Set up plot limits
    x_range = [X[:, 0].min(), X[:, 0].max()]
    y_range = [X[:, 1].min(), X[:, 1].max()]

    for i in traj_indices:
        traj = trajectories[i].trajectory
        if traj is not None and len(traj) > 0:
            valid_mask = ~np.any(np.isnan(traj), axis=1)
            traj_valid = traj[valid_mask]
            if len(traj_valid) > 0:
                x_range = [min(x_range[0], traj_valid[:, 0].min()),
                           max(x_range[1], traj_valid[:, 0].max())]
                y_range = [min(y_range[0], traj_valid[:, 1].min()),
                           max(y_range[1], traj_valid[:, 1].max())]

    # Add padding
    x_pad = (x_range[1] - x_range[0]) * 0.05
    y_pad = (y_range[1] - y_range[0]) * 0.05
    ax.set_xlim(x_range[0] - x_pad, x_range[1] + x_pad)
    ax.set_ylim(y_range[0] - y_pad, y_range[1] + y_pad)

    # Draw background points if requested
    if show_points:
        for c in range(1, n_clusters + 1):
            mask = clusters == c
            color_with_alpha = to_rgba(colors[c - 1], alpha=0.3)
            ax.scatter(X[mask, 0], X[mask, 1], c=[color_with_alpha], s=5)

    # Draw trajectories
    for i in traj_indices:
        traj = trajectories[i].trajectory
        cluster_id = clusters[i]

        if traj is not None and len(traj) > 1:
            valid_mask = ~np.any(np.isnan(traj), axis=1)
            traj_valid = traj[valid_mask]

            if len(traj_valid) > 1:
                color = colors[cluster_id - 1]
                line_color = to_rgba(color, alpha=line_alpha)

                # Draw trajectory line
                ax.plot(traj_valid[:, 0], traj_valid[:, 1], c=line_color, linewidth=1.5)

                # Mark start point (small circle)
                ax.scatter(traj_valid[0, 0], traj_valid[0, 1], c=[color],
                           s=20, marker="o", facecolors="none", edgecolors=color)

                # Mark end point (filled circle)
                ax.scatter(traj_valid[-1, 0], traj_valid[-1, 1], c=[color], s=20)

    # Draw cluster centers
    if show_centers and result.cluster_centers is not None:
        for c in range(n_clusters):
            ax.scatter(result.cluster_centers[c, 0], result.cluster_centers[c, 1],
                       c=[colors[c]], s=150, marker="D", edgecolors="black", linewidths=2)

    # Add legend
    legend_elements = []
    for c in range(1, n_clusters + 1):
        legend_elements.append(plt.scatter([], [], c=[colors[c - 1]], s=50,
                                           label=f"Cluster {c}"))
    legend_elements.append(plt.scatter([], [], c="gray", s=100, marker="D",
                                        edgecolors="black", label="Center"))
    ax.legend(handles=legend_elements, loc="upper right")

    ax.set_xlabel("X1")
    ax.set_ylabel("X2")
    ax.set_title(title)

    return fig
