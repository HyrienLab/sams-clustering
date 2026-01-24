"""
3D Tetrahedron Clustering Example

This example demonstrates clustering in 3D with 5 Gaussian clusters:
4 at the vertices of a tetrahedron and 1 at the center.
This matches the R package's 3D example in the README.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pysams import sams_cluster, plot_clusters

# Set random seed for reproducibility
np.random.seed(123)

n_per_cluster = 2000
sd_cluster = 0.3

# Vertices of a regular tetrahedron + center
vertices = np.array([
    [1, 1, 1],
    [1, -1, -1],
    [-1, 1, -1],
    [-1, -1, 1]
])
center = np.array([0, 0, 0])


def make_cov(sd, rho):
    """Create covariance matrix with given correlation."""
    cov_mat = np.full((3, 3), rho * sd**2)
    np.fill_diagonal(cov_mat, sd**2)
    return cov_mat


# Different correlations for each cluster
correlations = [0, 0.3, -0.3, 0.2, -0.2]

# Generate data
Y_list = []

# Clusters at tetrahedron vertices
for i in range(4):
    cov_mat = make_cov(sd_cluster, correlations[i])
    L = np.linalg.cholesky(cov_mat)
    data = np.random.randn(n_per_cluster, 3) @ L.T + vertices[i]
    Y_list.append(data)

# Cluster at center
cov_mat = make_cov(sd_cluster, correlations[4])
L = np.linalg.cholesky(cov_mat)
data = np.random.randn(n_per_cluster, 3) @ L.T + center
Y_list.append(data)

Y = np.vstack(Y_list)

print(f"Generated {len(Y)} points in 5 clusters (3D)")
print(f"Cluster centers:")
for i, v in enumerate(list(vertices) + [center]):
    print(f"  Cluster {i + 1}: {v}")

# Step 0: Initial fine-grained clustering
print("\n=== Step 0: Initial fine-grained clustering ===")
result = sams_cluster(
    Y,
    rho_k=0.005,
    max_iter=100,
    max_jump=0.02,
    merge_threshold=0.15,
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
    max_iter=500,
    max_jump=0.1,
    merge_threshold=0.3,
    use_parallel=True,
    verbose=True
)
print(f"Step 1: Found {result2.n_clusters} meta-clusters")

# Step 2: Cluster the meta-cluster centers
print("\n=== Step 2: Cluster the meta-cluster centers ===")
result3 = sams_cluster(
    Y,
    X=result2.cluster_centers,
    rho_k=0.1,
    max_iter=1000,
    max_jump=0.2,
    merge_threshold=0.5,
    use_parallel=True,
    verbose=True
)
print(f"Step 2: Found {result3.n_clusters} final clusters")

# Map original points to final clusters
clusters_step1 = result2.clusters[result.clusters - 1]
clusters_final = result3.clusters[clusters_step1 - 1]

print(f"\nFinal cluster sizes: {np.bincount(clusters_final)[1:]}")

# Create 3D visualization
fig = plt.figure(figsize=(16, 8))

# Original data
ax1 = fig.add_subplot(121, projection='3d')
ax1.scatter(Y[:, 0], Y[:, 1], Y[:, 2], c='gray', s=0.5, alpha=0.2)
ax1.set_xlabel("X1")
ax1.set_ylabel("X2")
ax1.set_zlabel("X3")
ax1.set_title(f"Original Data ({len(Y)} points)")

# Final clustering results
ax2 = fig.add_subplot(122, projection='3d')
colors = plt.cm.tab10(np.linspace(0, 1, 10))
for c in range(1, result3.n_clusters + 1):
    mask = clusters_final == c
    ax2.scatter(Y[mask, 0], Y[mask, 1], Y[mask, 2], c=[colors[c - 1]],
                s=1, alpha=0.3, label=f"Cluster {c}")
ax2.scatter(result3.cluster_centers[:, 0], result3.cluster_centers[:, 1],
            result3.cluster_centers[:, 2], c='black', s=200, marker='*',
            edgecolors='white', linewidths=2)
ax2.set_xlabel("X1")
ax2.set_ylabel("X2")
ax2.set_zlabel("X3")
ax2.set_title(f"SAMS Clustering: {result3.n_clusters} clusters")
ax2.legend(loc='upper left')

plt.tight_layout()
plt.savefig("multidimensional_example.png", dpi=150)
plt.show()

print("\nResults saved to multidimensional_example.png")
