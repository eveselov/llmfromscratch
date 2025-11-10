# Generalized plotting primitive that supports:
# - ✅ Multiple trajectories on one plot
# - ✅ Grouping trajectories by theme (e.g., layer vs context)
# - ✅ Custom labels, colors, and styles
# - ✅ Extensibility for future use cases

import matplotlib.pyplot as plt
import itertools
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap
import numpy as np

def normalize_points(points, scale=1.0):
    """Center and scale points to fit within a unit box."""
    mean = np.mean(points, axis=0)
    centered = points - mean
    max_range = np.max(np.abs(centered))
    if max_range == 0:
        return centered  # avoid division by zero
    return centered / max_range * scale

def normalize_all_points(trajectory_groups, scale=1.0):
    """Normalize all points across all trajectories together."""
    all_points = np.concatenate([
        traj["points"] for group in trajectory_groups for traj in group["trajectories"]
    ])
    mean = np.mean(all_points, axis=0)
    centered = all_points - mean
    max_range = np.max(np.abs(centered))
    if max_range == 0:
        return trajectory_groups  # avoid division by zero

    # Apply normalization to each trajectory
    normed_groups = []
    idx = 0
    for group in trajectory_groups:
        normed_trajs = []
        for traj in group["trajectories"]:
            n = len(traj["points"])
            normed = centered[idx:idx+n] / max_range * scale
            normed_trajs.append({**traj, "points": normed})
            idx += n
        normed_groups.append({**group, "trajectories": normed_trajs})
    return normed_groups

def reduce_embeddings(embeddings, method="pca"):
    if method == "pca":
        return PCA(n_components=2).fit_transform(embeddings)
    elif method == "tsne":
        return TSNE(n_components=2).fit_transform(embeddings)
    elif method == "umap":
        return umap.UMAP(n_components=2).fit_transform(embeddings)
    else:
        # Default to
        return PCA(n_components=2).fit_transform(embeddings)

def plot_embedding_trajectories(
    trajectory_groups,
    title="Embedding Trajectories",
    figsize=(8, 6),
    dpi=100,
    padding=0.05,
    show_labels=True,
    legend=True,
    grid=True,
    normalize=True,
    scale=1.0
):
    """
    Plot multiple groups of embedding trajectories.

    Parameters:
    - trajectory_groups: List of dicts, each representing a group.
        Each dict should have:
        {
            "label": str,  # Group label (e.g., "Layer Trajectory")
            "trajectories": List of dicts, each with:
                {
                    "points": np.ndarray of shape [T, 2],
                    "label": str,  # e.g., "token: fox"
                    "color": str (optional),
                    "style": str (optional, e.g., '-', '--', ':')
                }
        }
    - title: Plot title
    - figsize, dpi: Figure size and resolution
    - padding: Axis padding fraction
    - show_labels: Whether to annotate trajectory points
    - legend: Whether to show legend
    - grid: Whether to show grid
    - normalize: Whether to apply normalization for embeddings
    - scale: Controls zoom (works with normalization only)
    """

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi) # DPI control keeps memory usage predictable.

    color_cycle = itertools.cycle(plt.rcParams['axes.prop_cycle'].by_key()['color'])

    all_x, all_y = [], []

    if normalize:
        trajectory_groups = normalize_all_points(trajectory_groups, scale=scale)

    for group in trajectory_groups:
        for traj in group["trajectories"]:
            points = traj["points"]
            label = traj.get("label", "")
            color = traj.get("color", next(color_cycle))
            style = traj.get("style", "-")

            x, y = points[:, 0], points[:, 1]
            all_x.extend(x)
            all_y.extend(y)

            ax.plot(x, y, style, label=f"{group['label']} | {label}", color=color)
            if show_labels:
                for i, (px, py) in enumerate(points):
                    ax.text(px + padding, py + padding, f"{i}", fontsize=8, color=color)

    # Axis limits with padding
    # Padding ensures the plot has breathing room even if all points are nearly identical.
    # Explicit limits prevent Matplotlib from trying to auto-scale a near-zero range, 
    # which can cause rendering instability.
    x_min, x_max = min(all_x), max(all_x)
    y_min, y_max = min(all_y), max(all_y)
    x_pad = (x_max - x_min) * padding or 1e-4
    y_pad = (y_max - y_min) * padding or 1e-4

    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylim(y_min - y_pad, y_max + y_pad)

    ax.set_title(title)
    if grid:
        ax.grid(True)
    if legend:
        ax.legend(fontsize=9)
    return fig