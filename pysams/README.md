# pysams - Stochastic Approximation Mean-Shift Clustering

Python implementation of the SAMS algorithm for density-based clustering.

Implementation of the Stochastic Approximation Mean-Shift (SAMS) clustering algorithm proposed by Hyrien and Baran (2016). Mean-shift is an iterative procedure often used as a nonparametric clustering algorithm that defines clusters based on the modal regions of a density function. The algorithm is conceptually appealing and makes assumptions neither about the shape of the clusters nor about their number. However, with a complexity of O(n²) per iteration, it does not scale well to large datasets. SAMS performs density-based clustering much quicker than mean shift, yet delivers virtually identical results. This algorithm combines subsampling and a stochastic approximation procedure to achieve a potential complexity of O(n) at each step.

## Features

- **Adaptive bandwidths** - Automatic bandwidth selection based on local density
- **Parallel processing** - Multi-core support via joblib for large datasets
- **Smart initialization** - k-means++ style initialization for faster convergence
- **k-NN refinement** - Optional post-processing to improve cluster assignments
- **Hierarchical clustering** - Support for multi-scale analysis
- **Interactive demo** - Streamlit UI for parameter tuning and visualization

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install package
pip install -e .

# Or install with demo dependencies
pip install -e ".[demo]"
```

## Quick Start

```python
import numpy as np
from pysams import sams_cluster, plot_clusters, plot_trajectories

# Generate sample data: 2 clusters with 500 points each
np.random.seed(42)
data1 = np.random.randn(500, 2) * 0.5
data2 = np.random.randn(500, 2) * 0.5 + 2
Y = np.vstack([data1, data2])

# Run SAMS clustering
result = sams_cluster(Y,
                      rho_k=0.05,
                      max_iter=200,
                      max_jump=0.05,
                      merge_threshold=0.5,
                      use_parallel=True)

# View results
print(f"Clusters found: {result.n_clusters}")
plot_clusters(Y, result.clusters, result.cluster_centers)
plot_trajectories(result)
```

## Acceleration Through Iterative Meta Clustering

SAMS can further accelerate clustering by iteratively clustering the cluster centers from the previous level (steps). This allows significant reduction of the amount of computation and speed up computing time for large datasets:

```python
import numpy as np
from pysams import sams_cluster

np.random.seed(123)

# Generate 5 clusters with 5000 points each
n = 5000
data1 = np.random.randn(n, 2) * 0.25
data2 = np.random.randn(n, 2) * 0.5 + 1.5
data3 = np.random.randn(n, 2) * 0.75 - 1.5

# Correlated clusters using Cholesky decomposition
cov_pos = np.array([[0.5, -0.35], [-0.35, 0.5]])
L_pos = np.linalg.cholesky(cov_pos)
data4 = np.random.randn(n, 2) @ L_pos.T + np.array([2, -2])

cov_neg = np.array([[0.5, 0.35], [0.35, 0.5]])
L_neg = np.linalg.cholesky(cov_neg)
data5 = np.random.randn(n, 2) @ L_neg.T + np.array([-1.5, 1.5])

Y = np.vstack([data1, data2, data3, data4, data5])

# Step 0: Initial fine-grained clustering
result0 = sams_cluster(Y, rho_k=0.001, max_iter=50,
                       merge_threshold=0.1, use_parallel=True)

# Step 1: Cluster the cluster centers
result1 = sams_cluster(Y, X=result0.cluster_centers,
                       rho_k=0.05, max_iter=1000,
                       merge_threshold=0.25, use_parallel=True)

# Step 2: Cluster the meta-cluster centers
result2 = sams_cluster(Y, X=result1.cluster_centers,
                       rho_k=0.5, max_iter=10000,
                       merge_threshold=1.0, use_parallel=True)

# Map original points to final clusters
clusters_step1 = result1.clusters[result0.clusters - 1]
clusters_final = result2.clusters[clusters_step1 - 1]

print(f"Final clusters: {len(np.unique(clusters_final))}")
```

## A 3D Example

Clustering 5 Gaussian clusters in 3D: 4 at the vertices of a tetrahedron and 1 at the center, each with 2000 points and different correlation structures.

```python
import numpy as np
from pysams import sams_cluster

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

# Covariance matrix with correlation rho
def make_cov(sd, rho):
    cov_mat = np.full((3, 3), rho * sd**2)
    np.fill_diagonal(cov_mat, sd**2)
    return cov_mat

# Different correlations for each cluster
correlations = [0, 0.3, -0.3, 0.2, -0.2]

# Generate data
Y_list = []
for i in range(4):
    cov_mat = make_cov(sd_cluster, correlations[i])
    L = np.linalg.cholesky(cov_mat)
    data = np.random.randn(n_per_cluster, 3) @ L.T + vertices[i]
    Y_list.append(data)

cov_mat = make_cov(sd_cluster, correlations[4])
L = np.linalg.cholesky(cov_mat)
data = np.random.randn(n_per_cluster, 3) @ L.T + center
Y_list.append(data)

Y = np.vstack(Y_list)

# Step 0: Initial fine-grained clustering
result0 = sams_cluster(Y, rho_k=0.005, max_iter=100, max_jump=0.02,
                       merge_threshold=0.15, use_parallel=True)

# Step 1: Cluster the cluster centers
result1 = sams_cluster(Y, X=result0.cluster_centers, rho_k=0.05,
                       max_iter=500, max_jump=0.1,
                       merge_threshold=0.3, use_parallel=True)

# Step 2: Cluster the meta-cluster centers
result2 = sams_cluster(Y, X=result1.cluster_centers, rho_k=0.1,
                       max_iter=1000, max_jump=0.2,
                       merge_threshold=0.5, use_parallel=True)

# Map original points to final clusters
clusters_step1 = result1.clusters[result0.clusters - 1]
clusters_final = result2.clusters[clusters_step1 - 1]

print(f"Final clusters: {len(np.unique(clusters_final))}")
```

## Demo UI

The package includes an interactive Streamlit demo for exploring the algorithm:

```bash
# Install demo dependencies
pip install -e ".[demo]"

# Run Streamlit app
streamlit run app.py
```

### Demo Features

- **Data presets**: 2 Clusters (Simple), 5 Clusters (Complex), 3D Tetrahedron, Custom
- **Configurable parameters**: subsampling fraction, max iterations, merge threshold, max jump
- **Hierarchical mode**: Manual (fixed steps) or Auto (until stable)
- **Parallel processing**: Configurable number of cores
- **Visualization**: Side-by-side ground truth vs. results with matched colors, trajectory convergence plots

### Hosting on Hugging Face Spaces

The demo can be deployed to Hugging Face Spaces. A GitHub Actions workflow is included for automatic deployment on PR merge. See `.github/workflows/deploy-hf-spaces.yml`.

## Key Functions

| Function | Description |
|----------|-------------|
| `sams_cluster()` | Main clustering function |
| `sams_trajectory()` | Run SAMS for a single starting point |
| `plot_clusters()` | Visualize clustering results (1D/2D/3D) |
| `plot_trajectories()` | Visualize convergence trajectories |

## API Reference

### `sams_cluster(Y, X=None, **kwargs)`

Main clustering function.

**Parameters:**
- `Y` - Data matrix (n_samples, n_features)
- `X` - Optional starting points for trajectories (default: use Y)
- `rho_k` - Subsampling fraction (default: 0.05)
- `max_iter` - Maximum iterations per trajectory (default: 200)
- `merge_threshold` - Distance threshold for merging modes (default: 0.5)
- `max_jump` - Maximum step size per iteration (default: 0.05)
- `use_parallel` - Enable parallel processing (default: False)
- `n_cores` - Number of cores for parallel processing (default: all)
- `smart_init` - Fraction of points for smart initialization (default: None)
- `knn_bandwidth` - k for k-NN bandwidth approximation (default: None)

**Returns:** `SAMSResult` object with:
- `clusters` - Cluster assignments (1-indexed)
- `n_clusters` - Number of clusters found
- `cluster_centers` - Coordinates of cluster centers
- `final_positions` - Final positions of all trajectories
- `trajectories` - List of trajectory results

## Examples

See the `examples/` directory for detailed examples:
- `basic_example.py` - Simple two-cluster demonstration
- `hierarchical_example.py` - Multi-scale hierarchical clustering
- `multidimensional_example.py` - Higher-dimensional data

## Reference

Ollivier Hyrien and Andrea Baran (2016). Fast Nonparametric Density-Based Clustering of Large Data Sets Using a Stochastic Approximation Mean-Shift Algorithm. *Journal of Computational and Graphical Statistics*, 25(3): 899–916. doi:10.1080/10618600.2015.1051625

- [Taylor & Francis](https://www.tandfonline.com/doi/abs/10.1080/10618600.2015.1051625)
- [PubMed Central (PDF)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5417725/pdf/nihms-814938.pdf)
