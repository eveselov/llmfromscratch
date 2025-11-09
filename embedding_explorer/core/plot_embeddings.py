# Generalized plotting primitive that supports:
# - ✅ Multiple trajectories on one plot
# - ✅ Grouping trajectories by theme (e.g., layer vs context)
# - ✅ Custom labels, colors, and styles
# - ✅ Extensibility for future use cases

import matplotlib.pyplot as plt
import itertools

def plot_embedding_trajectories(
    trajectory_groups,
    title="Embedding Trajectories",
    figsize=(10, 8),
    dpi=100,
    padding=0.05,
    show_labels=True,
    legend=True,
    grid=True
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
    """

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    color_cycle = itertools.cycle(plt.rcParams['axes.prop_cycle'].by_key()['color'])

    all_x, all_y = [], []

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