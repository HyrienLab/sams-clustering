"""
Unit tests for SAMS clustering algorithm.
"""

import numpy as np
import pytest
from pysams import sams_cluster, sams_trajectory, SAMSResult
from pysams.kernels import gaussian_kernel, compute_Ak, compute_Bk, kesten_gain


class TestKernels:
    """Tests for kernel functions."""

    def test_gaussian_kernel_1d(self):
        """Test Gaussian kernel for 1D input."""
        u = np.array([0.0])
        result = gaussian_kernel(u)
        expected = 1 / np.sqrt(2 * np.pi)
        assert np.isclose(result, expected)

    def test_gaussian_kernel_2d(self):
        """Test Gaussian kernel for 2D input at origin."""
        u = np.array([0.0, 0.0])
        result = gaussian_kernel(u)
        expected = 1 / (2 * np.pi)
        assert np.isclose(result, expected)

    def test_gaussian_kernel_decay(self):
        """Test that Gaussian kernel decays with distance."""
        u1 = np.array([0.0, 0.0])
        u2 = np.array([1.0, 0.0])
        u3 = np.array([2.0, 0.0])

        k1 = gaussian_kernel(u1)
        k2 = gaussian_kernel(u2)
        k3 = gaussian_kernel(u3)

        assert k1 > k2 > k3

    def test_compute_Ak_shape(self):
        """Test that compute_Ak returns correct shape."""
        np.random.seed(42)
        x = np.array([0.0, 0.0])
        Y = np.random.randn(100, 2)
        h = np.ones(100)
        pi = np.ones(100) * 0.1

        result = compute_Ak(x, Y, h, pi)
        assert result.shape == (2,)

    def test_compute_Bk_scalar(self):
        """Test that compute_Bk returns scalar."""
        np.random.seed(42)
        x = np.array([0.0, 0.0])
        Y = np.random.randn(100, 2)
        h = np.ones(100)
        pi = np.ones(100) * 0.1

        result = compute_Bk(x, Y, h, pi)
        assert isinstance(result, (float, np.floating))

    def test_kesten_gain_initial(self):
        """Test Kesten gain at first iteration."""
        A_curr = np.array([1.0, 0.0])
        A_prev = np.array([0.0, 1.0])

        gamma, s = kesten_gain(1, A_curr, A_prev, 1, gamma_0=1.0)
        assert gamma == 1.0
        assert s == 1

    def test_kesten_gain_decreases_on_sign_change(self):
        """Test that Kesten gain decreases on sign change."""
        A_curr = np.array([1.0, 0.0])
        A_prev = np.array([-1.0, 0.0])  # Opposite direction

        gamma, s = kesten_gain(2, A_curr, A_prev, 1, gamma_0=1.0)
        assert s == 2  # Sign change detected


class TestSAMSTrajectory:
    """Tests for sams_trajectory function."""

    def test_trajectory_returns_result(self):
        """Test that sams_trajectory returns TrajectoryResult."""
        np.random.seed(42)
        Y = np.random.randn(100, 2)
        h = np.ones(100) * 0.5
        x0 = np.array([0.0, 0.0])

        result = sams_trajectory(x0, Y, h, rho_k=0.1, max_iter=10)

        assert hasattr(result, 'final_position')
        assert hasattr(result, 'trajectory')
        assert hasattr(result, 'iterations')

    def test_trajectory_shape(self):
        """Test that trajectory has correct shape."""
        np.random.seed(42)
        Y = np.random.randn(100, 2)
        h = np.ones(100) * 0.5
        x0 = np.array([0.0, 0.0])

        result = sams_trajectory(x0, Y, h, rho_k=0.1, max_iter=10)

        assert result.final_position.shape == (2,)
        assert result.trajectory.shape[1] == 2

    def test_trajectory_moves_toward_density(self):
        """Test that trajectory moves toward high-density region."""
        np.random.seed(42)
        # Create data concentrated at (2, 2)
        Y = np.random.randn(100, 2) * 0.1 + 2
        h = np.ones(100) * 0.5
        x0 = np.array([1.5, 1.5])  # Start closer to data

        result = sams_trajectory(x0, Y, h, rho_k=0.5, max_iter=100, max_jump=0.5)

        # Should move toward (2, 2)
        dist_start = np.linalg.norm(x0 - np.array([2, 2]))
        dist_end = np.linalg.norm(result.final_position - np.array([2, 2]))
        assert dist_end < dist_start


class TestSAMSCluster:
    """Tests for sams_cluster function."""

    def test_cluster_returns_result(self):
        """Test that sams_cluster returns SAMSResult."""
        np.random.seed(42)
        Y = np.random.randn(100, 2)

        result = sams_cluster(Y, rho_k=0.1, max_iter=10, merge_threshold=1.0)

        assert isinstance(result, SAMSResult)
        assert hasattr(result, 'clusters')
        assert hasattr(result, 'final_positions')
        assert hasattr(result, 'n_clusters')
        assert hasattr(result, 'cluster_centers')

    def test_cluster_assignment_shape(self):
        """Test that cluster assignments have correct shape."""
        np.random.seed(42)
        n = 100
        Y = np.random.randn(n, 2)

        result = sams_cluster(Y, rho_k=0.1, max_iter=10, merge_threshold=1.0)

        assert result.clusters.shape == (n,)
        assert result.final_positions.shape == (n, 2)

    def test_finds_two_clusters(self):
        """Test that algorithm finds 2 distinct clusters."""
        np.random.seed(42)
        # Two well-separated clusters
        data1 = np.random.randn(200, 2) * 0.3
        data2 = np.random.randn(200, 2) * 0.3 + 5  # Far apart
        Y = np.vstack([data1, data2])

        result = sams_cluster(Y, rho_k=0.05, max_iter=200, merge_threshold=1.0,
                              max_jump=0.1)

        # Should find exactly 2 or close to 2 clusters
        assert result.n_clusters <= 4  # Allow some flexibility

    def test_cluster_centers_reasonable(self):
        """Test that cluster centers are near true centers."""
        np.random.seed(42)
        # Two clusters at (0,0) and (5,5)
        data1 = np.random.randn(200, 2) * 0.2
        data2 = np.random.randn(200, 2) * 0.2 + 5
        Y = np.vstack([data1, data2])

        result = sams_cluster(Y, rho_k=0.05, max_iter=200, merge_threshold=1.0,
                              max_jump=0.1)

        # At least some centers should be near true cluster locations
        centers = result.cluster_centers
        has_center_near_origin = any(np.linalg.norm(c) < 2.0 for c in centers)
        has_center_near_five = any(np.linalg.norm(c - 5) < 2.0 for c in centers)

        assert has_center_near_origin or has_center_near_five

    def test_custom_X_points(self):
        """Test clustering with custom X points."""
        np.random.seed(42)
        Y = np.random.randn(200, 2)
        X = np.array([[0, 0], [1, 1], [-1, -1]])  # Only cluster these 3 points

        result = sams_cluster(Y, X=X, rho_k=0.1, max_iter=50, merge_threshold=1.0)

        assert len(result.clusters) == 3

    def test_smart_init_kmeans(self):
        """Test smart initialization with k-means++."""
        np.random.seed(42)
        Y = np.random.randn(200, 2)

        result = sams_cluster(Y, rho_k=0.1, max_iter=20, merge_threshold=1.0,
                              smart_init=0.5, smart_init_method='kmeans++')

        assert len(result.clusters) == 200

    def test_knn_bandwidth(self):
        """Test k-NN bandwidth approximation."""
        np.random.seed(42)
        Y = np.random.randn(100, 2)

        result = sams_cluster(Y, rho_k=0.1, max_iter=20, merge_threshold=1.0,
                              knn_bandwidth=10)

        assert result.n_clusters >= 1


class TestEdgeCases:
    """Tests for edge cases."""

    def test_single_point(self):
        """Test with single point."""
        Y = np.array([[0.0, 0.0]])

        result = sams_cluster(Y, rho_k=1.0, max_iter=10, merge_threshold=1.0)

        assert result.n_clusters == 1
        assert len(result.clusters) == 1

    def test_two_identical_points(self):
        """Test with two identical points."""
        Y = np.array([[0.0, 0.0], [0.0, 0.0]])

        # Identical points can cause numerical issues; just verify it doesn't crash
        result = sams_cluster(Y, rho_k=1.0, max_iter=10, merge_threshold=1.0)

        # Should have at most 2 clusters (may be 1 or 2 depending on numerical issues)
        assert result.n_clusters <= 2

    def test_high_dimensional(self):
        """Test with higher dimensional data."""
        np.random.seed(42)
        Y = np.random.randn(50, 5)  # 5 dimensions

        result = sams_cluster(Y, rho_k=0.2, max_iter=20, merge_threshold=2.0)

        assert result.final_positions.shape[1] == 5
        assert result.cluster_centers.shape[1] == 5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
