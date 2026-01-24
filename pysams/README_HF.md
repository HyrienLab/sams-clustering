---
title: SAMS Clustering Demo
emoji: 🔬
colorFrom: blue
colorTo: purple
sdk: streamlit
sdk_version: 1.28.0
app_file: app.py
pinned: false
license: mit
---

# SAMS Clustering Demo

Interactive demonstration of the **Stochastic Approximation Mean-Shift (SAMS)** clustering algorithm.

## Features

- **O(n) complexity** per iteration (vs O(n²) for classical mean-shift)
- **Density-based clustering** - automatically determines number of clusters
- **Interactive parameter tuning** - adjust algorithm parameters in real-time
- **2D and 3D visualization** - see clustering results and convergence trajectories

## Usage

1. Select a data preset or configure custom data generation
2. Adjust SAMS parameters in the sidebar
3. Click "Generate Data & Run Clustering"
4. Explore the visualization and cluster statistics

## Reference

Hyrien, O. & Baran, A. (2016). Fast Nonparametric Density-Based Clustering of Large Data Sets
Using a Stochastic Approximation Mean-Shift Algorithm. *Journal of Computational and Graphical Statistics*, 25(3), 899-916.

## Links

- [GitHub Repository](https://github.com/HyrienLab/sams-clustering)
- [Paper (Taylor & Francis)](https://www.tandfonline.com/doi/abs/10.1080/10618600.2015.1051625)
