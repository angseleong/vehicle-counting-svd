"""Load CDnet 2014 frames, ground-truth masks, and the temporal ROI."""

from pathlib import Path

import cv2
import numpy as np


def frame_count(root):
    """Return the number of input frames in a CDnet video folder.

    Args:
        root: Path to the video folder, for example ``data/highway``.

    Returns:
        Number of ``input/in*.jpg`` files.
    """
    return len(list(Path(root, "input").glob("in*.jpg")))


def frame_size(root):
    """Return ``(width, height)`` of the original input frames."""
    h, w = cv2.imread(str(Path(root, "input", "in000001.jpg")), cv2.IMREAD_GRAYSCALE).shape
    return w, h


def load_temporal_roi(root):
    """Read the evaluation frame range from ``temporalROI.txt``.

    Args:
        root: Path to the video folder.

    Returns:
        Tuple ``(first, last)`` of 1-based frame numbers, both inclusive.
    """
    first, last = Path(root, "temporalROI.txt").read_text().split()
    return int(first), int(last)


def load_frames(root, size=None):
    """Load every input frame as grayscale.

    Args:
        root: Path to the video folder.
        size: Optional ``(width, height)`` to resize each frame with area
            interpolation. ``None`` keeps the original size.

    Returns:
        ``uint8`` array of shape ``(n, height, width)``. Index ``i`` holds
        frame number ``i + 1``.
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
    """Load the ground-truth mask of one frame.

    Args:
        root: Path to the video folder.
        frame: 1-based frame number.

    Returns:
        ``uint8`` array with CDnet labels 0, 50, 85, 170, and 255.
    """
    gt = cv2.imread(str(Path(root, "groundtruth", f"gt{frame:06d}.png")), cv2.IMREAD_GRAYSCALE)
    if gt is None:
        raise FileNotFoundError(f"Missing ground truth {frame} in {root}")
    return gt
