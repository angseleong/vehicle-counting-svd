import numpy as np

from src.lanes import count_loops, find_lanes, line_band


def test_line_band_uses_rows_near_line():
    m = np.zeros((20, 10), bool)
    m[12, 3] = True
    m[18, 7] = True
    assert line_band(m, 10, half=2).nonzero()[0].tolist() == [3]


def test_find_lanes_two_peaks():
    x = np.arange(200)
    occ = np.exp(-((x - 60) / 15) ** 2) + np.exp(-((x - 140) / 15) ** 2)
    loops = find_lanes(occ)
    assert len(loops) == 2
    assert loops[0][0] < 60 < loops[0][1] and loops[1][0] < 140 < loops[1][1]
    assert loops[0][1] <= 100 <= loops[1][0]


def test_side_by_side_counts_two():
    band = np.zeros((30, 200), bool)
    band[5:15, 30:170] = True  # satu blob nutup dua lajur
    ev = count_loops(band, [(40, 80), (120, 160)])
    assert [e["lane"] for e in ev] == [0, 1]
    assert all(e["frame"] == 1 + 9 for e in ev)


def test_gap_splits_same_lane_and_spike_ignored():
    band = np.zeros((40, 100), bool)
    band[2:10, 40:60] = True
    band[13:20, 40:60] = True  # celah 3 frame
    band[30, 40:60] = True  # noise 1 frame
    ev = count_loops(band, [(40, 60)])
    assert [e["frame"] for e in ev] == [1 + 5, 1 + 16]
