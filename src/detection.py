"""Foreground mask from a background model."""

import numpy as np


def difference_mask(A, B, threshold):
    """Mark pixels whose absolute difference from the background exceeds a threshold.

    Args:
        A: Data matrix or image.
        B: Background with the same shape as ``A``.
        threshold: Gray-level threshold ``T``.

    Returns:
        Boolean array, ``True`` where ``|A - B| > T``.
    """
    return np.abs(A - B) > threshold
