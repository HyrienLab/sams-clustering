"""
Hierarchical Meta-Clustering Example

This example demonstrates acceleration through iterative meta-clustering,
equivalent to the R package's hierarchical example in the README.
"""

import numpy as np
import matplotlib.pyplot as plt
from pysams import sams_cluster, plot_clusters

# Set random seed for reproducibility
np.random.seed(123)

# Generate 5 clusters with 5000 points each
n = 5000

data1 = np.random.randn(n, 2) * 0.25  # mean=(0,0), sd=0.25
data2 = np.random.randn(n, 2) * 0.5 + 1.5  # mean=(1.5,1.5), sd=0.5
data3 = np.random.randn(n, 2) * 0.75 - 1.5  # mean=(-1.5,-1.5), sd=0.75

# Correlated clusters using Cholesky decomposition
cov_pos = np.array([[0.5, -0.35], [-0.35, 0.5]])
L_pos = np.linalg.cholesky(cov_pos)
data4 = np.random.randn(n, 2) @ L_pos.T + np.array([2, -2])

cov_neg = np.array([[0.5, 0.35], [0.35, 0.5]])
L_neg = np.linalg.cholesky(cov_neg)
data5 = np.random.randn(n, 2) @ L_neg.T + np.array([-1.5, 1.5])

Y = np.vstack([data1, data2, data3, data4, data5])

print(f"Generated {len(Y)} points in 5 clusters")
print(f"Total points: {len(Y)}")

# Step 0: Initial fine-grained clustering
print("\n=== Step 0: Initial fine-grained clustering ===")
result = sams_cluster(
    Y,
    rho_k=0.001,
    max_iter=50,
    merge_threshold=0.1,
    use_parallel=True,
    verbose=True
)
print(f"Step 0: Found {result.n_clusters} initial clusters")

# Step 1: Cluster the cluster centers
print("\n=== Step 1: Cluster the cluster centers ===")
result2 = sams_cluster(
    Y,
    X=result.cluster_centers,
    rho_k=0.05,
    max_iter=1000,
    merge_threshold=0.25,
    use_parallel=True,
    verbose=True
)
print(f"Step 1: Found {result2.n_clusters} meta-clusters")

# Step 2: Cluster the meta-cluster centers
print("\n=== Step 2: Cluster the meta-cluster centers ===")
result3 = sams_cluster(
    Y,
    X=result2.cluster_centers,
    rho_k=0.5,
    max_iter=10000,
    merge_threshold=1.0,
    use_parallel=True,
    verbose=True
)
print(f"Step 2: Found {result3.n_clusters} final clusters")

# Map original points to final clusters
clusters_step1 = result2.clusters[result.clusters - 1]  # Python is 0-indexed
clusters_final = result3.clusters[clusters_step1 - 1]

print(f"\nFinal cluster sizes: {np.bincount(clusters_final)[1:]}")

# Create visualization
fig, axes = plt.subplots(2, 2, figsize=(14, 14))

# Original data
ax = axes[0, 0]
ax.scatter(Y[:, 0], Y[:, 1], c='gray', s=1, alpha=0.3)
ax.set_xlabel("X1")
ax.set_ylabel("X2")
ax.set_title(f"Original Data ({len(Y)} points)")

# Step 0 results
ax = axes[0, 1]
colors = plt.cm.tab20(np.linspace(0, 1, 20))
for c in range(1, min(result.n_clusters + 1, 21)):
    mask = result.clusters == c
    ax.scatter(Y[mask, 0], Y[mask, 1], c=[colors[c - 1]], s=1, alpha=0.5)
ax.scatter(result.cluster_centers[:, 0], result.cluster_centers[:, 1],
           c='black', s=50, marker='x')
ax.set_xlabel("X1")
ax.set_ylabel("X2")
ax.set_title(f"Step 0: {result.n_clusters} initial clusters")

# Step 1 results (meta-clustering)
ax = axes[1, 0]
for c in range(1, result2.n_clusters + 1):
    mask = clusters_step1 == c
    ax.scatter(Y[mask, 0], Y[mask, 1], c=[colors[c - 1]], s=1, alpha=0.5)
ax.scatter(result2.cluster_centers[:, 0], result2.cluster_centers[:, 1],
           c='black', s=100, marker='*', edgecolors='white')
ax.set_xlabel("X1")
ax.set_ylabel("X2")
ax.set_title(f"Step 1: {result2.n_clusters} meta-clusters")

# Final results
ax = axes[1, 1]
colors_final = plt.cm.tab10(np.linspace(0, 1, 10))
for c in range(1, result3.n_clusters + 1):
    mask = clusters_final == c
    ax.scatter(Y[mask, 0], Y[mask, 1], c=[colors_final[c - 1]], s=1, alpha=0.5)
ax.scatter(result3.cluster_centers[:, 0], result3.cluster_centers[:, 1],
           c='black', s=200, marker='*', edgecolors='white', linewidths=2)
ax.set_xlabel("X1")
ax.set_ylabel("X2")
ax.set_title(f"Step 2: {result3.n_clusters} final clusters")

plt.tight_layout()
plt.savefig("hierarchical_example.png", dpi=150)
plt.show()

print("\nResults saved to hierarchical_example.png")
