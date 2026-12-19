import numpy as np

from src.evaluation import match_counts, pixel_metrics


def test_ignored_labels_do_not_affect_pixel_metrics():
    gt = np.array([[255, 255, 0, 50, 85, 170]], np.uint8)
    base = np.array([[True, False, True, False, False, False]])
    noisy = base.copy()
    noisy[0, 4:] = True  # foreground di 85 dan 170
    a, b = pixel_metrics([base], [gt]), pixel_metrics([noisy], [gt])
    assert a == b
    assert (a["tp"], a["fp"], a["fn"]) == (1, 1, 1)


def test_shadow_counts_as_negative():
    gt = np.array([[50]], np.uint8)
    assert pixel_metrics([np.array([[True]])], [gt])["fp"] == 1


def test_count_matching_is_one_to_one():
    program = [(100, 50), (104, 52), (300, 200)]
    manual = [(102, 55), (400, 100)]
    r = match_counts(program, manual)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 2, 1)
    assert r["matched"] == [(1, 0)]  # gap frame seri, x lebih dekat menang


def test_count_matching_tolerance():
    assert match_counts([(100, 100)], [(111, 100)])["tp"] == 0
    assert match_counts([(100, 100)], [(110, 140)])["tp"] == 1
    assert match_counts([(100, 100)], [(110, 141)])["tp"] == 0
