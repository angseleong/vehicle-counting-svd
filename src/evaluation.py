"""Pixel and count metrics."""

import numpy as np

POSITIVE, NEGATIVE = (255,), (0, 50)  # 85 dan 170 diabaikan


def prf(tp, fp, fn):
    """Precision, recall, F1. Returns 0 when a ratio is undefined."""
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def pixel_counts(mask, gt):
    """TP, FP, FN of one frame. Only pixels labeled 0, 50 or 255 count."""
    pos = np.isin(gt, POSITIVE)
    neg = np.isin(gt, NEGATIVE)
    return (int(np.sum(mask & pos)), int(np.sum(mask & neg)), int(np.sum(~mask & pos)))


def pixel_metrics(masks, gts):
    """Sum TP, FP, FN over all frames, then compute precision, recall, F1.

    Args:
        masks: Iterable of bool masks.
        gts: Iterable of ground-truth arrays, same order.
    """
    tp = fp = fn = 0
    for m, g in zip(masks, gts):
        a, b, c = pixel_counts(m, g)
        tp, fp, fn = tp + a, fp + b, fn + c
    p, r, f = prf(tp, fp, fn)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f}


def match_counts(program, manual, max_frames=10, max_x=40):
    """One-to-one matching of program and manual count events.

    Pairs within max_frames and max_x are matched closest-first (by frame gap,
    then x gap).

    Args:
        program: List of (frame, x).
        manual: List of (frame, x).

    Returns:
        Dict with tp, fp, fn, precision, recall, f1, relative_error and the
        matched index pairs.
    """
    pairs = sorted(
        (abs(pf - mf), abs(px - mx), i, j)
        for i, (pf, px) in enumerate(program)
        for j, (mf, mx) in enumerate(manual)
        if abs(pf - mf) <= max_frames and abs(px - mx) <= max_x
    )
    used_p, used_m, matched = set(), set(), []
    for _, _, i, j in pairs:
        if i not in used_p and j not in used_m:
            used_p.add(i)
            used_m.add(j)
            matched.append((i, j))
    tp = len(matched)
    fp, fn = len(program) - tp, len(manual) - tp
    p, r, f = prf(tp, fp, fn)
    rel = abs(len(program) - len(manual)) / len(manual) if manual else 0.0
    return {"program": len(program), "manual": len(manual), "tp": tp, "fp": fp, "fn": fn,
            "precision": p, "recall": r, "f1": f, "relative_error": rel,
            "matched": sorted(matched)}
