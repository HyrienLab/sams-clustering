"""
pysams - Stochastic Approximation Mean-Shift Clustering

Python implementation of the SAMS algorithm for density-based clustering.
Based on Hyrien & Baran (2016).
"""

from .sams import sams_cluster, sams_trajectory, SAMSResult
from .kernels import gaussian_kernel, compute_Ak, compute_Bk, kesten_gain
from .plot import plot_clusters, plot_trajectories

__version__ = "0.1.0"
__all__ = [
    "sams_cluster",
    "sams_trajectory",
    "SAMSResult",
    "gaussian_kernel",
    "compute_Ak",
    "compute_Bk",
    "kesten_gain",
    "plot_clusters",
    "plot_trajectories",
]
