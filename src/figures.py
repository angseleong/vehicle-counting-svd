"""Figures for the paper. Every figure reads only values passed in from saved results."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 8, "font.family": "serif"})


def singular_values_plot(sigma, cumulative_energy, path):
    """Plot singular values (log scale) and cumulative energy against index.

    Args:
        sigma: First singular values, large to small.
        cumulative_energy: ``E_k`` for ``k = 1..len(sigma)``.
        path: Output PNG path.
    """
    idx = range(1, len(sigma) + 1)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.4, 3.6), sharex=True)
    ax1.semilogy(idx, sigma, "o-", color="black", markersize=3)
    ax1.set_ylabel("Singular value")
    ax1.grid(True, which="both", linewidth=0.3)
    ax2.plot(idx, [100 * e for e in cumulative_energy], "s-", color="black", markersize=3)
    ax2.set_ylabel("Cumulative energy (%)")
    ax2.set_xlabel("Index i")
    ax2.grid(True, linewidth=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def image_grid(images, titles, path, cols=4):
    """Save grayscale images side by side with a title under each one.

    Args:
        images: List of 2-D arrays.
        titles: One label per image.
        path: Output PNG path.
        cols: Number of columns.
    """
    rows = -(-len(images) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(1.75 * cols, 1.5 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, img, title in zip(axes.flat, images, titles):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, y=-0.2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
