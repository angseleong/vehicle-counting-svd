"""Foreground mask, morphology, and blobs."""

import cv2
import numpy as np


def difference_mask(A, B, threshold):
    """True where |A - B| > threshold."""
    return np.abs(A - B) > threshold


def clean_mask(mask, size, open_size=3, close_size=5, close_iter=2):
    """Resize a small mask (nearest) to size=(w, h), then opening and closing.

    Returns:
        uint8 mask with values 0 and 1.
    """
    m = cv2.resize(mask.astype(np.uint8), tuple(size), interpolation=cv2.INTER_NEAREST)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((open_size, open_size), np.uint8))
    p = close_size * close_iter  # pad nol, biar blob di tepi nggak melebar
    m = np.pad(m, p)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close_size, close_size), np.uint8),
                         iterations=close_iter)
    return np.ascontiguousarray(m[p:-p, p:-p])


def find_blobs(mask, min_area):
    """Connected components with area >= min_area.

    Returns:
        (blobs, kept). blobs is a list of dicts with centroid (x, y),
        bbox (x, y, w, h) and area. kept is the mask with small blobs removed.
    """
    _, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= min_area) + 1
    blobs = [{"centroid": (float(cents[i, 0]), float(cents[i, 1])),
              "bbox": tuple(int(v) for v in stats[i, :4]),
              "area": int(stats[i, cv2.CC_STAT_AREA])} for i in keep]
    return blobs, np.isin(labels, keep)
