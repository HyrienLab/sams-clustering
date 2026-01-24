"""
SAMS Clustering Demo - Streamlit App

Interactive demonstration of the Stochastic Approximation Mean-Shift clustering algorithm.
"""

import streamlit as st
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time

from pysams import sams_cluster

st.set_page_config(
    page_title="SAMS Clustering Demo",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 SAMS Clustering Demo")
st.markdown("""
**Stochastic Approximation Mean-Shift (SAMS)** is a density-based nonparametric clustering algorithm
that achieves O(n) complexity per iteration, making it suitable for large datasets.

Based on: *Hyrien & Baran (2016). Fast Nonparametric Density-Based Clustering of Large Data Sets
Using a Stochastic Approximation Mean-Shift Algorithm. JCGS.*
""")

# Sidebar for parameters
st.sidebar.header("Data Generation")

# Data generation parameters
data_preset = st.sidebar.selectbox(
    "Data Preset",
    ["2 Clusters (Simple)", "5 Clusters (Complex)", "3D Tetrahedron", "Custom"]
)

# Points per cluster - available for all presets
if data_preset == "Custom":
    n_clusters_gen = st.sidebar.slider("Number of clusters", 2, 10, 3)
    n_points = st.sidebar.slider("Points per cluster", 100, 10000, 500)
    n_dims = st.sidebar.selectbox("Dimensions", [2, 3])
    cluster_spread = st.sidebar.slider("Cluster spread (std)", 0.1, 1.0, 0.5)
else:
    # Default points per cluster for each preset
    default_points = {
        "2 Clusters (Simple)": 500,
        "5 Clusters (Complex)": 5000,
        "3D Tetrahedron": 2000
    }
    n_points = st.sidebar.slider(
        "Points per cluster",
        100, 10000,
        default_points.get(data_preset, 500),
        help="Number of points to generate per cluster"
    )
    n_clusters_gen = None
    n_dims = None
    cluster_spread = None

seed = st.sidebar.number_input("Random seed", value=42, min_value=0)

st.sidebar.header("SAMS Parameters")

rho_k = st.sidebar.slider(
    "Subsampling fraction (rho_k)",
    0.001, 0.2, 0.05,
    help="Fraction of points to subsample at each iteration. Smaller = faster but noisier."
)

max_iter = st.sidebar.slider(
    "Max iterations",
    50, 500, 200,
    help="Maximum iterations per trajectory."
)

merge_threshold = st.sidebar.slider(
    "Merge threshold",
    0.1, 2.0, 0.5,
    help="Distance threshold for merging nearby modes into the same cluster."
)

max_jump = st.sidebar.slider(
    "Max jump size",
    0.01, 0.5, 0.05,
    help="Maximum step size per iteration for stability."
)

use_hierarchical = st.sidebar.checkbox(
    "Use hierarchical meta-clustering",
    value=False,
    help="Apply multi-level clustering for better results on complex data."
)

if use_hierarchical:
    hierarchical_mode = st.sidebar.radio(
        "Hierarchical step mode",
        ["Manual (fixed steps)", "Auto (until stable)"],
        help="Manual: specify number of steps. Auto: stop when cluster count stabilizes."
    )

    if hierarchical_mode == "Manual (fixed steps)":
        n_hierarchical_steps = st.sidebar.slider(
            "Number of hierarchical steps",
            2, 5, 2,
            help="Number of meta-clustering iterations. Step 0 uses finer parameters, subsequent steps refine."
        )
        auto_hierarchical = False
    else:
        n_hierarchical_steps = 10  # Max steps for auto mode
        auto_hierarchical = True
        st.sidebar.info("Auto mode stops when cluster count stabilizes (max 10 steps).")

    # Per-step subsampling configuration
    step0_rho_factor = st.sidebar.slider(
        "Step 0 rho factor (%)",
        0.1, 5.0, 1.0,
        step=0.1,
        help="Percentage multiplier for rho_k in Step 0. Smaller = finer initial clustering."
    ) / 100  # Convert percentage to decimal
else:
    hierarchical_mode = None
    n_hierarchical_steps = 2
    auto_hierarchical = False
    step0_rho_factor = 0.01  # 1% default

use_parallel = st.sidebar.checkbox(
    "Use parallel processing",
    value=True,
    help="Enable multi-core parallel processing for faster clustering."
)

if use_parallel:
    import multiprocessing
    import os
    # Detect HuggingFace Spaces environment (free tier has 2 vCPUs)
    if os.environ.get("SPACE_ID"):
        max_cores = 2  # HuggingFace free tier limit
    else:
        # Use sched_getaffinity for containers, fallback to cpu_count()
        try:
            max_cores = len(os.sched_getaffinity(0))
        except AttributeError:
            max_cores = multiprocessing.cpu_count()
    n_cores = st.sidebar.slider(
        "Number of cores",
        1, max_cores, max(1, max_cores - 1),
        help=f"Your system has {max_cores} cores available."
    )
else:
    n_cores = 1


def generate_data(preset, seed_val, n_clusters=3, n_pts=500, dims=2, spread=0.5):
    """Generate sample data based on preset or custom parameters."""
    np.random.seed(seed_val)

    if preset == "2 Clusters (Simple)":
        n = n_pts  # Use configurable points per cluster
        data1 = np.random.randn(n, 2) * 0.5
        data2 = np.random.randn(n, 2) * 0.5 + 2
        Y = np.vstack([data1, data2])
        true_labels = np.array([1] * n + [2] * n)

    elif preset == "5 Clusters (Complex)":
        n = n_pts  # Use configurable points per cluster
        data1 = np.random.randn(n, 2) * 0.25
        data2 = np.random.randn(n, 2) * 0.5 + 1.5
        data3 = np.random.randn(n, 2) * 0.75 - 1.5

        cov_pos = np.array([[0.5, -0.35], [-0.35, 0.5]])
        L_pos = np.linalg.cholesky(cov_pos)
        data4 = np.random.randn(n, 2) @ L_pos.T + np.array([2, -2])

        cov_neg = np.array([[0.5, 0.35], [0.35, 0.5]])
        L_neg = np.linalg.cholesky(cov_neg)
        data5 = np.random.randn(n, 2) @ L_neg.T + np.array([-1.5, 1.5])

        Y = np.vstack([data1, data2, data3, data4, data5])
        true_labels = np.array([1] * n + [2] * n + [3] * n + [4] * n + [5] * n)

    elif preset == "3D Tetrahedron":
        n_per = n_pts  # Use configurable points per cluster
        sd = 0.3
        vertices = np.array([
            [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]
        ])
        center = np.array([0, 0, 0])
        correlations = [0, 0.3, -0.3, 0.2, -0.2]

        Y_list = []
        labels = []

        for i in range(4):
            cov = np.full((3, 3), correlations[i] * sd**2)
            np.fill_diagonal(cov, sd**2)
            L = np.linalg.cholesky(cov)
            data = np.random.randn(n_per, 3) @ L.T + vertices[i]
            Y_list.append(data)
            labels.extend([i + 1] * n_per)

        cov = np.full((3, 3), correlations[4] * sd**2)
        np.fill_diagonal(cov, sd**2)
        L = np.linalg.cholesky(cov)
        data = np.random.randn(n_per, 3) @ L.T + center
        Y_list.append(data)
        labels.extend([5] * n_per)

        Y = np.vstack(Y_list)
        true_labels = np.array(labels)

    else:  # Custom
        Y_list = []
        labels = []

        # Generate cluster centers spread out
        if dims == 2:
            angles = np.linspace(0, 2 * np.pi, n_clusters, endpoint=False)
            centers = np.column_stack([3 * np.cos(angles), 3 * np.sin(angles)])
        else:
            # For 3D, use random centers
            centers = np.random.randn(n_clusters, dims) * 3

        for i in range(n_clusters):
            data = np.random.randn(n_pts, dims) * spread + centers[i]
            Y_list.append(data)
            labels.extend([i + 1] * n_pts)

        Y = np.vstack(Y_list)
        true_labels = np.array(labels)

    return Y, true_labels


# Generate data button
if st.sidebar.button("Generate Data & Run Clustering", type="primary"):

    # Generate data
    with st.spinner("Generating data..."):
        Y, true_labels = generate_data(
            data_preset, seed, n_clusters_gen, n_points, n_dims, cluster_spread
        )

    st.session_state['Y'] = Y
    st.session_state['true_labels'] = true_labels

    # Run SAMS clustering
    with st.spinner("Running SAMS clustering..."):
        start_time = time.time()

        if use_hierarchical and len(Y) > 2000:
            # Hierarchical meta-clustering with configurable steps
            hierarchical_results = []
            cluster_counts = []

            # Step 0: Initial fine-grained clustering
            result0 = sams_cluster(
                Y,
                rho_k=rho_k * step0_rho_factor,
                max_iter=50,
                merge_threshold=merge_threshold / 5,
                max_jump=max_jump,
                use_parallel=use_parallel,
                n_cores=n_cores,
                verbose=False
            )
            hierarchical_results.append(result0)
            cluster_counts.append(result0.n_clusters)

            # Subsequent steps: cluster the cluster centers
            current_centers = result0.cluster_centers
            prev_n_clusters = result0.n_clusters

            for step in range(1, n_hierarchical_steps):
                result_step = sams_cluster(
                    Y,
                    X=current_centers,
                    rho_k=rho_k,
                    max_iter=max_iter,
                    merge_threshold=merge_threshold,
                    max_jump=max_jump,
                    use_parallel=use_parallel,
                    n_cores=n_cores,
                    verbose=False
                )
                hierarchical_results.append(result_step)
                cluster_counts.append(result_step.n_clusters)

                # Auto mode: stop if cluster count stabilizes
                if auto_hierarchical and result_step.n_clusters == prev_n_clusters:
                    break

                current_centers = result_step.cluster_centers
                prev_n_clusters = result_step.n_clusters

            # Map original points through all steps
            # Start with original cluster assignments from step 0
            clusters_final = hierarchical_results[0].clusters.copy()

            # Chain through subsequent steps
            for i in range(1, len(hierarchical_results)):
                # Map each point's cluster to the new cluster assignment
                clusters_final = hierarchical_results[i].clusters[clusters_final - 1]

            result = hierarchical_results[-1]
            result_clusters = clusters_final

            # Store hierarchical info for display
            st.session_state['hierarchical_steps'] = len(hierarchical_results)
            st.session_state['cluster_counts'] = cluster_counts

        else:
            result = sams_cluster(
                Y,
                rho_k=rho_k,
                max_iter=max_iter,
                merge_threshold=merge_threshold,
                max_jump=max_jump,
                use_parallel=use_parallel,
                n_cores=n_cores,
                verbose=False
            )
            result_clusters = result.clusters

            # Clear hierarchical info if not using hierarchical mode
            if 'hierarchical_steps' in st.session_state:
                del st.session_state['hierarchical_steps']
            if 'cluster_counts' in st.session_state:
                del st.session_state['cluster_counts']

        elapsed_time = time.time() - start_time

    st.session_state['result'] = result
    st.session_state['result_clusters'] = result_clusters
    st.session_state['elapsed_time'] = elapsed_time

# Display results
if 'Y' in st.session_state and 'result' in st.session_state:
    Y = st.session_state['Y']
    true_labels = st.session_state['true_labels']
    result = st.session_state['result']
    result_clusters = st.session_state['result_clusters']
    elapsed_time = st.session_state['elapsed_time']

    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Points", len(Y))
    with col2:
        st.metric("Dimensions", Y.shape[1])
    with col3:
        st.metric("Clusters Found", result.n_clusters)
    with col4:
        st.metric("Time (s)", f"{elapsed_time:.2f}")

    # Hierarchical clustering info
    if 'hierarchical_steps' in st.session_state:
        n_steps = st.session_state['hierarchical_steps']
        cluster_counts = st.session_state['cluster_counts']
        st.info(f"**Hierarchical clustering:** {n_steps} steps completed. "
                f"Cluster counts per step: {' → '.join(map(str, cluster_counts))}")

    # Match predicted clusters to true clusters for consistent coloring
    def match_clusters(true_labels, pred_labels):
        """Match predicted clusters to true clusters based on maximum overlap."""
        true_unique = np.unique(true_labels)
        pred_unique = np.unique(pred_labels)

        # Build overlap matrix
        overlap = np.zeros((len(pred_unique), len(true_unique)))
        for i, pred_c in enumerate(pred_unique):
            pred_mask = pred_labels == pred_c
            for j, true_c in enumerate(true_unique):
                true_mask = true_labels == true_c
                overlap[i, j] = np.sum(pred_mask & true_mask)

        # Greedy matching: assign each pred cluster to its best true cluster
        pred_to_true = {}
        for i, pred_c in enumerate(pred_unique):
            best_true_idx = np.argmax(overlap[i])
            pred_to_true[pred_c] = true_unique[best_true_idx]

        return pred_to_true

    # Create matched labels for consistent coloring
    cluster_mapping = match_clusters(true_labels, result_clusters)
    matched_labels = np.array([cluster_mapping[c] for c in result_clusters])

    # Create color map based on true labels
    colors = px.colors.qualitative.Set1
    true_unique = np.unique(true_labels)
    color_map = {str(c): colors[(i) % len(colors)] for i, c in enumerate(true_unique)}

    # Visualizations
    if Y.shape[1] == 2:
        # 2D visualization
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Data (True Labels)")
            fig1 = go.Figure()
            for i, label in enumerate(np.unique(true_labels)):
                mask = true_labels == label
                fig1.add_trace(go.Scatter(
                    x=Y[mask, 0], y=Y[mask, 1],
                    mode='markers',
                    marker=dict(size=6, opacity=0.7, color=colors[i % len(colors)]),
                    name=f'Cluster {label}'
                ))
            fig1.update_layout(title="Ground Truth", xaxis_title="X1", yaxis_title="X2")
            st.plotly_chart(fig1, use_container_width=True)

        with col2:
            st.subheader("SAMS Clustering Results")
            fig2 = go.Figure()
            for i, label in enumerate(np.unique(matched_labels)):
                mask = matched_labels == label
                fig2.add_trace(go.Scatter(
                    x=Y[mask, 0], y=Y[mask, 1],
                    mode='markers',
                    marker=dict(size=6, opacity=0.7, color=colors[i % len(colors)]),
                    name=f'Cluster {label}'
                ))
            # Add cluster centers
            fig2.add_trace(go.Scatter(
                x=result.cluster_centers[:, 0],
                y=result.cluster_centers[:, 1],
                mode='markers',
                marker=dict(size=18, symbol='x', color='black', line=dict(width=3, color='white')),
                name='Centers'
            ))
            fig2.update_layout(title=f"SAMS: {result.n_clusters} clusters", xaxis_title="X1", yaxis_title="X2")
            st.plotly_chart(fig2, use_container_width=True)

        # Trajectory visualization
        st.subheader("Trajectory Convergence")

        n_traj_show = min(50, len(result.trajectories))
        traj_indices = np.random.choice(len(result.trajectories), n_traj_show, replace=False)

        fig3 = go.Figure()

        # Background points
        fig3.add_trace(go.Scatter(
            x=Y[:, 0], y=Y[:, 1],
            mode='markers',
            marker=dict(size=3, color='lightgray', opacity=0.3),
            name='Data points',
            showlegend=True
        ))

        # Trajectories
        for idx in traj_indices:
            traj = result.trajectories[idx].trajectory
            if traj is not None:
                valid = ~np.any(np.isnan(traj), axis=1)
                traj_valid = traj[valid]
                if len(traj_valid) > 1:
                    matched_cluster = matched_labels[idx]
                    traj_color = color_map.get(str(matched_cluster), colors[0])
                    fig3.add_trace(go.Scatter(
                        x=traj_valid[:, 0], y=traj_valid[:, 1],
                        mode='lines',
                        line=dict(width=1, color=traj_color),
                        opacity=0.5,
                        showlegend=False
                    ))

        # Centers
        fig3.add_trace(go.Scatter(
            x=result.cluster_centers[:, 0],
            y=result.cluster_centers[:, 1],
            mode='markers',
            marker=dict(size=15, symbol='diamond', color='black', line=dict(width=2, color='white')),
            name='Centers'
        ))

        fig3.update_layout(
            title=f"Convergence Trajectories ({n_traj_show} shown)",
            xaxis_title="X1",
            yaxis_title="X2",
            showlegend=True
        )
        st.plotly_chart(fig3, use_container_width=True)

    else:
        # 3D visualization
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Data (True Labels)")
            fig1 = px.scatter_3d(
                x=Y[:, 0], y=Y[:, 1], z=Y[:, 2],
                color=true_labels.astype(str),
                title="Ground Truth",
                labels={'x': 'X1', 'y': 'X2', 'z': 'X3', 'color': 'Cluster'},
                color_discrete_sequence=colors
            )
            fig1.update_traces(marker=dict(size=3, opacity=0.7))
            st.plotly_chart(fig1, use_container_width=True)

        with col2:
            st.subheader("SAMS Clustering Results")
            fig2 = px.scatter_3d(
                x=Y[:, 0], y=Y[:, 1], z=Y[:, 2],
                color=matched_labels.astype(str),  # Use matched labels for consistent colors
                title=f"SAMS: {result.n_clusters} clusters",
                labels={'x': 'X1', 'y': 'X2', 'z': 'X3', 'color': 'Cluster'},
                color_discrete_sequence=colors
            )
            fig2.update_traces(marker=dict(size=3, opacity=0.7))

            # Add cluster centers (plotted last to ensure visibility)
            fig2.add_trace(go.Scatter3d(
                x=result.cluster_centers[:, 0],
                y=result.cluster_centers[:, 1],
                z=result.cluster_centers[:, 2],
                mode='markers',
                marker=dict(
                    size=12,
                    symbol='diamond',
                    color='black',
                    line=dict(width=2, color='white')
                ),
                name='Centers'
            ))
            st.plotly_chart(fig2, use_container_width=True)

    # Cluster statistics
    st.subheader("Cluster Statistics")
    cluster_sizes = np.bincount(result_clusters)[1:]
    stats_df = {
        'Cluster': list(range(1, result.n_clusters + 1)),
        'Size': cluster_sizes,
        'Center X1': result.cluster_centers[:, 0],
        'Center X2': result.cluster_centers[:, 1],
    }
    if Y.shape[1] == 3:
        stats_df['Center X3'] = result.cluster_centers[:, 2]

    st.dataframe(stats_df, use_container_width=True)

else:
    st.info("👈 Configure parameters in the sidebar and click 'Generate Data & Run Clustering' to start.")

    # Show example
    st.subheader("About SAMS")
    st.markdown("""
    ### Key Features

    - **O(n) complexity** per iteration (vs O(n²) for classical mean-shift)
    - **Density-based clustering** - finds modes of the density function
    - **No need to specify number of clusters** - automatically determined
    - **Handles arbitrarily-shaped clusters** - non-Gaussian, non-convex
    - **Robust to outliers** - limited influence on clustering results

    ### Algorithm Steps

    1. **Bandwidth computation** - Adaptive bandwidths based on local density
    2. **Trajectory tracking** - Each point follows density gradient to find local mode
    3. **Mode merging** - Nearby modes are merged into clusters
    4. **Assignment** - Points are assigned to clusters based on their final positions

    ### Parameters

    - **rho_k**: Subsampling fraction - smaller values are faster but noisier
    - **max_iter**: Maximum iterations per trajectory
    - **merge_threshold**: Distance for merging nearby modes
    - **max_jump**: Maximum step size for stability
    """)

# Footer
st.markdown("---")
st.markdown("""
**Reference:** Hyrien, O. & Baran, A. (2016). Fast Nonparametric Density-Based Clustering of Large Data Sets
Using a Stochastic Approximation Mean-Shift Algorithm. *Journal of Computational and Graphical Statistics*, 25(3), 899-916.
""")
