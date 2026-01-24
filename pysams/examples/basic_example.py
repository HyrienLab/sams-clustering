"""
Basic SAMS Clustering Example

This example demonstrates basic 2-cluster detection, equivalent to the
R package's Quick Start example in the README.
"""

import numpy as np
import matplotlib.pyplot as plt
from pysams import sams_cluster, plot_clusters, plot_trajectories

# Set random seed for reproducibility
np.random.seed(42)

# Generate sample data: 2 clusters with 500 points each
# This matches the R example exactly
data1 = np.random.randn(500, 2) * 0.5  # mean=0, sd=0.5
data2 = np.random.randn(500, 2) * 0.5 + 2  # mean=2, sd=0.5
Y = np.vstack([data1, data2])

print(f"Generated {len(Y)} points in 2 clusters")

# Run SAMS clustering with the same parameters as the R example
result = sams_cluster(
    Y,
    rho_k=0.05,
    max_iter=200,
    max_jump=0.05,
    merge_threshold=0.5,
    use_parallel=True,
    verbose=True
)

# View results
print(f"\nClusters found: {result.n_clusters}")
print(f"Cluster sizes: {np.bincount(result.clusters)[1:]}")
print(f"Cluster centers:\n{result.cluster_centers}")

# Create visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Plot clustering results
ax1 = axes[0]
colors = plt.cm.tab10(np.linspace(0, 1, 10))
for c in range(1, result.n_clusters + 1):
    mask = result.clusters == c
    ax1.scatter(Y[mask, 0], Y[mask, 1], c=[colors[c - 1]], s=10, alpha=0.6,
                label=f"Cluster {c}")
ax1.scatter(result.cluster_centers[:, 0], result.cluster_centers[:, 1],
            c='black', s=200, marker='*', edgecolors='white', linewidths=1.5,
            label='Centers')
ax1.set_xlabel("X1")
ax1.set_ylabel("X2")
ax1.set_title("SAMS Clustering Results")
ax1.legend()

# Plot trajectories
ax2 = axes[1]
plot_trajectories(result, n_trajectories=100, ax=ax2)
ax2.set_title("SAMS Trajectory Convergence")

plt.tight_layout()
plt.savefig("basic_clustering.png", dpi=150)
plt.show()

print("\nResults saved to basic_clustering.png")
