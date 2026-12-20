"""Lane loops: count vehicles per lane at the counting line.

A blob that holds several vehicles side by side still covers several lanes,
so each lane gets its own virtual loop on the line and counts on its own.
"""

import numpy as np


def line_band(mask, line_y, half=2):
    """Bool row: True where any pixel within `half` rows of the line is foreground."""
    y = int(round(line_y))
    return mask[max(0, y - half):y + half + 1].any(axis=0)


def find_lanes(occupancy, smooth=15, min_peak=0.3, min_sep=30, loop_frac=0.5):
    """Lanes from how often each x on the line is foreground.

    Args:
        occupancy: Fraction of frames each x is foreground, shape (width,).
        smooth: Box filter width in pixels.
        min_peak: A lane peak must reach this fraction of the highest peak.
        min_sep: Lane peaks closer than this (pixels) are one lane.
        loop_frac: Loop width as a fraction of the lane width.

    Returns:
        List of (lo, hi) pixel ranges, one loop per lane, left to right.
    """
    s = np.convolve(occupancy, np.ones(smooth) / smooth, mode="same")
    if s.max() <= 0:
        return []
    cand = [x for x in range(1, len(s) - 1)
            if s[x] >= s[x - 1] and s[x] > s[x + 1] and s[x] >= min_peak * s.max()]
    peaks = []
    for x in sorted(cand, key=lambda x: -s[x]):
        if all(abs(x - p) >= min_sep for p in peaks):
            peaks.append(x)
    peaks.sort()
    cuts = [a + int(np.argmin(s[a:b])) for a, b in zip(peaks, peaks[1:])]
    loops = []
    for i, p in enumerate(peaks):
        gaps = [p - cuts[i - 1]] if i > 0 else []
        gaps += [cuts[i] - p] if i < len(cuts) else []
        h = loop_frac * (min(gaps) if gaps else min_sep)
        loops.append((max(0, int(p - h)), min(len(s), int(p + h) + 1)))
    return loops


def count_loops(band, loops, on=0.5, off=0.2, min_on=2, min_off=2, first_frame=1):
    """Count vehicles per lane from the line band of every frame.

    A loop turns on after `min_on` frames with coverage >= on, and off after
    `min_off` frames with coverage < off. One on period is one vehicle,
    reported at the middle frame of the period.

    Args:
        band: Bool array (n_frames, width) from line_band.
        loops: (lo, hi) per lane from find_lanes.

    Returns:
        Events {"frame", "x", "lane", "start", "end"} sorted by frame.
    """
    events = []
    for lane, (lo, hi) in enumerate(loops):
        cover = band[:, lo:hi].mean(axis=1)
        active, start, run_on, run_off = False, 0, 0, 0
        for t, c in enumerate(cover):
            if not active:
                run_on = run_on + 1 if c >= on else 0
                if run_on == min_on:
                    active, start, run_off = True, t - min_on + 1, 0
            else:
                run_off = run_off + 1 if c < off else 0
                if run_off == min_off:
                    active, run_on = False, 0
                    end = t - min_off
                    events.append(_event(start, end, lo, hi, lane, first_frame))
        if active:
            events.append(_event(start, len(cover) - 1, lo, hi, lane, first_frame))
    return sorted(events, key=lambda e: e["frame"])


def _event(start, end, lo, hi, lane, first_frame):
    return {"frame": first_frame + (start + end) // 2, "x": (lo + hi) / 2, "lane": lane,
            "start": first_frame + start, "end": first_frame + end}


def lane_count(band, cfg, first_frame=1):
    """find_lanes + count_loops with the settings in cfg (the lane_loops dict)."""
    loops = find_lanes(band.mean(axis=0), cfg["smooth"], cfg["min_peak"], cfg["min_sep"],
                       cfg["loop_frac"])
    events = count_loops(band, loops, cfg["on"], cfg["off"], cfg["min_on"], cfg["min_off"],
                         first_frame)
    return loops, events
