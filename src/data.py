"""Load CDnet 2014 frames, ground truth, and the temporal ROI."""

from pathlib import Path

import cv2
import numpy as np


def frame_count(root):
    """Number of input frames in a CDnet video folder."""
    return len(list(Path(root, "input").glob("in*.jpg")))


def frame_size(root):
    """(width, height) of the original frames."""
    h, w = cv2.imread(str(Path(root, "input", "in000001.jpg")), cv2.IMREAD_GRAYSCALE).shape
    return w, h


WORK_WIDTH = 320  # min_area dan max_distance di-tune di lebar 320


def work_size(root):
    """(width, height) the pipeline works at: 320 wide, same aspect, even height."""
    w, h = frame_size(root)
    return WORK_WIDTH, round(WORK_WIDTH * h / w / 2) * 2


def load_temporal_roi(root):
    """(first, last) evaluation frame, 1-based and inclusive."""
    first, last = Path(root, "temporalROI.txt").read_text().split()
    return int(first), int(last)


def load_frames(root, size=None):
    """Load all frames as grayscale.

    Args:
        root: Video folder, e.g. data/highway.
        size: Optional (width, height) to resize to.

    Returns:
        uint8 array (n, h, w). Index i is frame i + 1.
    """
    frames = []
    for i in range(1, frame_count(root) + 1):
        img = cv2.imread(str(Path(root, "input", f"in{i:06d}.jpg")), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Missing frame {i} in {root}")
        frames.append(img)
    frames = np.stack(frames)
    return frames if size is None else resize_frames(frames, size)


def resize_frames(frames, size):
    """Resize (n, h, w) frames to size=(width, height) with area interpolation."""
    return np.stack([cv2.resize(f, tuple(size), interpolation=cv2.INTER_AREA) for f in frames])


def load_manual_count(path):
    """Manual count as a list of (frame, x)."""
    with open(path) as f:
        next(f)
        return [(int(r[1]), float(r[2])) for r in (line.strip().split(",") for line in f) if r[0]]


def load_groundtruth(root, frame, size=None):
    """Ground-truth mask of one frame (labels 0, 50, 85, 170, 255), resized nearest to size."""
    gt = cv2.imread(str(Path(root, "groundtruth", f"gt{frame:06d}.png")), cv2.IMREAD_GRAYSCALE)
    if gt is None:
        raise FileNotFoundError(f"Missing ground truth {frame} in {root}")
    return gt if size is None else cv2.resize(gt, tuple(size), interpolation=cv2.INTER_NEAREST)
