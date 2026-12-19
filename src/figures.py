"""Figures for the paper."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 8, "font.family": "serif"})


def singular_values_plot(sigma, cumulative_energy, path):
    """Singular values (log) and cumulative energy vs index."""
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
    """Grayscale or RGB images in a grid, label under each one."""
    rows = -(-len(images) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(1.75 * cols, 1.5 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, img, title in zip(axes.flat, images, titles):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def draw_tracking(frame, assigned, line_y, count):
    """Draw boxes, track IDs, the counting line and the running count on a frame.

    Args:
        frame: Grayscale or BGR uint8 image.
        assigned: List of (track_id, blob) for this frame.
        line_y: Row of the counting line.
        count: Count so far.

    Returns:
        BGR image.
    """
    import cv2

    img = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame.copy()
    cv2.line(img, (0, line_y), (img.shape[1] - 1, line_y), (0, 0, 255), 1)
    for tid, blob in assigned:
        x, y, w, h = blob["bbox"]
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 1)
        cx, cy = (int(round(v)) for v in blob["centroid"])
        cv2.circle(img, (cx, cy), 2, (0, 255, 0), -1)
        cv2.putText(img, f"ID {tid}", (x, max(y - 3, 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                    (0, 255, 255), 1)
    cv2.putText(img, f"Count: {count}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return img


def slit_scan_plot(rows, first_frame, path, events=(), chunk=250):
    """Slit-scan image: one row of pixels per frame, in side-by-side chunks.

    Args:
        rows: uint8 array (n_frames, width), the pixel row at the counting line.
        first_frame: Frame number of rows[0].
        path: Output PNG path.
        events: Optional count events ({"frame", "x"}) drawn as crosses.
        chunk: Frames per panel.
    """
    n = len(rows)
    panels = -(-n // chunk)
    fig, axes = plt.subplots(1, panels, figsize=(2.3 * panels, 9), squeeze=False)
    for p, ax in enumerate(axes.flat):
        lo, hi = p * chunk, min((p + 1) * chunk, n)
        f0, f1 = first_frame + lo, first_frame + hi - 1
        ax.imshow(rows[lo:hi], cmap="gray", vmin=0, vmax=255, aspect="auto",
                  extent=(0, rows.shape[1], f1 + 0.5, f0 - 0.5), interpolation="nearest")
        for e in events:
            if f0 <= e["frame"] <= f1:
                ax.plot(e["x"], e["frame"], "x", color="red", markersize=6, mew=1.5)
        ax.set_yticks(range(f0 - f0 % 25 + 25, f1 + 1, 25))
        ax.set_yticks(range(f0 - f0 % 5 + 5, f1 + 1, 5), minor=True)
        ax.grid(True, which="minor", axis="y", linewidth=0.15, color="cyan")
        ax.grid(True, which="major", axis="y", linewidth=0.5, color="yellow")
        ax.set_xticks(range(0, rows.shape[1] + 1, 80))
        ax.set_xticks(range(0, rows.shape[1] + 1, 40), minor=True)
        ax.set_xlabel("x (pixel)")
        ax.set_ylabel("Frame")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
