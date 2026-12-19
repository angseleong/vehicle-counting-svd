import numpy as np

from src.detection import clean_mask, find_blobs
from src.tracking import CentroidTracker, LineCounter, distance


def run(path, line_y=100):
    tracker, counter = CentroidTracker(40, 5), LineCounter(line_y)
    for f, p in enumerate(path, start=1):
        cents = [p] if p is not None else []
        counter.update(f, cents, tracker.update(cents))
    return counter.events


def test_distance():
    assert round(distance((60, 148), (58, 153)), 2) == 5.39


def test_crossing_counted_once_even_if_it_wobbles():
    path = [(50, 90), (50, 98), (50, 103), (50, 97), (50, 104), (50, 115)]
    events = run(path)
    assert len(events) == 1 and events[0]["frame"] == 3


def test_no_crossing_not_counted():
    assert run([(50, 60), (52, 70), (54, 80), (56, 95)]) == []


def test_track_survives_short_gap_and_dies_after_long_gap():
    tracker = CentroidTracker(40, 5)
    tid = tracker.update([(10, 10)])[0][0]
    for _ in range(5):
        tracker.update([])
    assert tracker.update([(12, 12)])[0][0] == tid
    for _ in range(6):
        tracker.update([])
    assert tracker.update([(12, 12)])[0][0] != tid


def test_closest_pairs_matched_first():
    tracker = CentroidTracker(40, 5)
    a, b = [r[0] for r in tracker.update([(0, 0), (30, 0)])]
    assert [r[0] for r in tracker.update([(28, 0), (2, 0)])] == [b, a]


def test_blobs_and_cleaning():
    small = np.zeros((12, 16), bool)
    small[2:6, 2:6] = True
    small[9, 12] = True  # noise, hilang setelah opening
    mask = clean_mask(small, (32, 24))
    blobs, kept = find_blobs(mask, 10)
    assert len(blobs) == 1
    assert blobs[0]["area"] == kept.sum() == 64
    assert blobs[0]["centroid"] == (7.5, 7.5)
