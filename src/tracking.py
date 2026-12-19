"""Centroid tracker and line counter."""

import numpy as np


def distance(p, q):
    """Euclidean distance between two points."""
    return float(np.hypot(p[0] - q[0], p[1] - q[1]))


class CentroidTracker:
    """Greedy nearest-centroid tracker.

    Args:
        max_distance: Largest allowed match distance in pixels.
        max_missing: A track is dropped after missing more than this many frames.
    """

    def __init__(self, max_distance, max_missing):
        self.max_distance = max_distance
        self.max_missing = max_missing
        self.tracks = {}  # id -> {"centroid", "missing"}
        self.next_id = 0

    def update(self, centroids):
        """Match this frame's centroids to tracks.

        Returns:
            One (track_id, previous_centroid) per centroid, in the same order.
            previous_centroid is None for a new track.
        """
        ids = list(self.tracks)
        result = [None] * len(centroids)
        used = set()
        if ids and centroids:
            T = np.array([self.tracks[i]["centroid"] for i in ids])
            C = np.array(centroids)
            D = np.linalg.norm(T[:, None, :] - C[None, :, :], axis=2)
            for t, b in zip(*np.unravel_index(np.argsort(D, axis=None), D.shape)):
                if D[t, b] > self.max_distance:
                    break
                if ids[t] in used or result[b] is not None:
                    continue
                tid = ids[t]
                used.add(tid)
                result[b] = (tid, self.tracks[tid]["centroid"])
                self.tracks[tid] = {"centroid": tuple(centroids[b]), "missing": 0}
        for tid in ids:
            if tid not in used:
                self.tracks[tid]["missing"] += 1
                if self.tracks[tid]["missing"] > self.max_missing:
                    del self.tracks[tid]
        for b, c in enumerate(centroids):
            if result[b] is None:
                self.tracks[self.next_id] = {"centroid": tuple(c), "missing": 0}
                result[b] = (self.next_id, None)
                self.next_id += 1
        return result


class LineCounter:
    """Counts a track once when its centroid crosses the line y = line_y."""

    def __init__(self, line_y):
        self.line_y = line_y
        self.counted = set()
        self.events = []  # {"frame", "track_id", "x"}

    def update(self, frame, centroids, assignments):
        """Check every matched track for a crossing in this frame."""
        for c, (tid, prev) in zip(centroids, assignments):
            if prev is None or tid in self.counted:
                continue
            if (prev[1] < self.line_y) != (c[1] < self.line_y):
                self.counted.add(tid)
                self.events.append({"frame": frame, "track_id": tid, "x": round(c[0], 1)})
