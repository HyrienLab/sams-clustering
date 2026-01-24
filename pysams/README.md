# pysams - Stochastic Approximation Mean-Shift Clustering

Python implementation of the SAMS algorithm for density-based clustering, based on Hyrien & Baran (2016).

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

## Running the Demo

```bash
# Install demo dependencies
pip install -e ".[demo]"

# Run Streamlit app
streamlit run app.py
```

## Reference

Ollivier Hyrien and Andrea Baran (2016). Fast Nonparametric Density-Based Clustering of Large Data Sets Using a Stochastic Approximation Mean-Shift Algorithm. *Journal of Computational and Graphical Statistics*, 25(3): 899-916.
