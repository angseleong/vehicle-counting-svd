"""Run every experiment and write all results to the results folder.

Usage:
    python run_experiments.py --config config.json
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from src import data, figures
from src.svd_background import (
    energy,
    lowrank_background,
    mean_background,
    median_background,
    svd_via_eigh,
    video_matrix,
)


def e1_singular_values(A, U, sigma, cfg, out):
    """E1: singular values, energy, and a check against ``np.linalg.svd``."""
    n = cfg["e1_count"]
    cum = [energy(sigma, k) for k in range(1, n + 1)]
    with open(out / "e1_singular_values.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["i", "sigma", "cumulative_energy"])
        for i in range(n):
            w.writerow([i + 1, f"{sigma[i]:.6f}", f"{cum[i]:.6f}"])
    figures.singular_values_plot(sigma[:n], cum, out / "e1_singular_values.png")

    t0 = time.perf_counter()
    ref = np.linalg.svd(A, compute_uv=False)
    ref_time = time.perf_counter() - t0
    rel_err = np.abs(sigma[:10] - ref[:10]) / ref[:10]
    orth_err = np.abs(U[:, :10].T @ U[:, :10] - np.eye(10)).max()
    return {
        "max_relative_error_top10": float(rel_err.max()),
        "max_orthogonality_error_top10": float(orth_err),
        "numpy_svd_seconds": ref_time,
        "energy_at_ranks": {str(k): energy(sigma, k) for k in cfg["ranks"]},
    }


def background_preview(A, U, cfg, shape, out):
    """Save the background of one tuning frame for every rank, mean, and median."""
    j = cfg["preview_frame"] - 1
    images = [A[:, j].reshape(shape)]
    titles = [f"Frame {j + 1}"]
    for k in cfg["ranks"]:
        images.append(lowrank_background(A[:, [j]], U, k).reshape(shape))
        titles.append(f"SVD k={k}")
    images += [mean_background(A)[:, 0].reshape(shape), median_background(A)[:, 0].reshape(shape)]
    titles += ["Mean", "Median"]
    images = [np.clip(im, 0, 255) for im in images]
    figures.image_grid(images, titles, out / f"backgrounds_frame{j + 1}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json")
    cfg = json.loads(Path(parser.parse_args().config).read_text())
    out = Path(cfg["results_dir"])
    out.mkdir(parents=True, exist_ok=True)

    root = cfg["data_dir"]
    first, last = data.load_temporal_roi(root)
    frames = data.load_frames(root, cfg["svd_size"])
    dataset = {
        "frames": int(len(frames)),
        "original_size": list(data.frame_size(root)),
        "svd_size": cfg["svd_size"],
        "evaluation_range": [first, last],
    }
    print("Dataset:", dataset)

    A = video_matrix(frames)
    t0 = time.perf_counter()
    U, sigma, _ = svd_via_eigh(A)
    svd_time = time.perf_counter() - t0

    summary = {"dataset": dataset, "svd_seconds": svd_time}
    summary["e1"] = e1_singular_values(A, U, sigma, cfg, out)
    background_preview(A, U, cfg, frames.shape[1:], out)

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
