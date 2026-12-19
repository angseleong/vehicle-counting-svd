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
        if size is not None:
            img = cv2.resize(img, tuple(size), interpolation=cv2.INTER_AREA)
        frames.append(img)
    return np.stack(frames)


def load_groundtruth(root, frame):
    """Ground-truth mask of one frame (labels 0, 50, 85, 170, 255)."""
    gt = cv2.imread(str(Path(root, "groundtruth", f"gt{frame:06d}.png")), cv2.IMREAD_GRAYSCALE)
    if gt is None:
        raise FileNotFoundError(f"Missing ground truth {frame} in {root}")
    return gt
