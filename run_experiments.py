"""Run every experiment and write all results to the results folder.

Usage:
    python run_experiments.py --config config.json
"""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from src import data, figures
from src.detection import clean_mask, difference_mask, find_blobs
from src.evaluation import match_counts, pixel_metrics
from src.lanes import lane_count, line_band
from src.tracking import CentroidTracker, LineCounter
from src.svd_background import (
    energy,
    lowrank_background,
    mean_background,
    median_background,
    svd_via_eigh,
    video_matrix,
)


def e1_singular_values(A, U, sigma, cfg, out):
    """E1: singular values, energy, check vs np.linalg.svd."""
    n = cfg["e1_count"]
    cum = [energy(sigma, k) for k in range(1, n + 1)]
    with open(out / "e1_singular_values.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["i", "sigma", "cumulative_energy"])
        for i in range(n):
            w.writerow([i + 1, f"{sigma[i]:.6f}", f"{cum[i]:.6f}"])
    figures.singular_values_plot(sigma[:n], cum, out / "e1_singular_values.png")

    t0 = time.perf_counter()
    ref = np.linalg.svd(A, compute_uv=False)
    ref_time = time.perf_counter() - t0
    rel_err = np.abs(sigma[:10] - ref[:10]) / ref[:10]
    orth_err = np.abs(U[:, :10].T @ U[:, :10] - np.eye(10)).max()
    return {
        "max_relative_error_top10": float(rel_err.max()),
        "max_orthogonality_error_top10": float(orth_err),
        "numpy_svd_seconds": ref_time,
        "energy_at_ranks": {str(k): energy(sigma, k) for k in cfg["ranks"]},
    }


def background_preview(A, U, cfg, shape, out):
    """Background of one tuning frame for each rank, mean, median."""
    j = cfg["preview_frame"] - 1
    images = [A[:, j].reshape(shape)]
    titles = [f"Frame {j + 1}"]
    for k in cfg["ranks"]:
        images.append(lowrank_background(A[:, [j]], U, k).reshape(shape))
        titles.append(f"SVD k={k}")
    images += [mean_background(A)[:, 0].reshape(shape), median_background(A)[:, 0].reshape(shape)]
    titles += ["Mean", "Median"]
    images = [np.clip(im, 0, 255) for im in images]
    figures.image_grid(images, titles, out / f"backgrounds_frame{j + 1}.png")


def count_vehicles(A, B, cfg, frame_ids, small_shape, full_size):
    """Mask, blobs, tracking and counting on the given 1-based frames.

    Returns:
        (masks, assigned, events). masks[f] is the final bool mask at full size,
        assigned[f] the (track_id, blob) pairs, events the count events.
    """
    tracker = CentroidTracker(cfg["max_distance"], cfg["max_missing"])
    counter = LineCounter(cfg["line_y"])
    masks, assigned = {}, {}
    for f in frame_ids:
        j = f - 1
        small = difference_mask(A[:, j], B[:, j], cfg["threshold"]).reshape(small_shape)
        blobs, masks[f] = find_blobs(clean_mask(small, full_size), cfg["min_area"])
        cents = [b["centroid"] for b in blobs]
        pairs = tracker.update(cents)
        counter.update(f, cents, pairs)
        assigned[f] = [(tid, b) for (tid, _), b in zip(pairs, blobs)]
    return masks, assigned, counter.events


def tuning_preview(A, B, full, cfg, small_shape, out):
    """Tuning frames only: annotated frames, masks, and slit-scan with program counts."""
    first_eval, _ = data.load_temporal_roi(cfg["data_dir"])
    ids = range(1, first_eval)
    size = full.shape[2], full.shape[1]
    masks, assigned, events = count_vehicles(A, B, cfg, ids, small_shape, size)
    tdir = out / "tuning"
    tdir.mkdir(exist_ok=True)
    counts = np.searchsorted([e["frame"] for e in events], list(ids), side="right")
    show = cfg["tuning_preview_frames"]
    images, titles = [], []
    for f in show:
        img = figures.draw_tracking(full[f - 1], assigned[f], cfg["line_y"], counts[f - 1])
        images += [img[:, :, ::-1], masks[f].astype(np.uint8) * 255]
        titles += [f"Frame {f}", f"Mask {f}"]
    figures.image_grid(images, titles, tdir / "tuning_frames.png", cols=4)
    sweep = []
    for ly in cfg["line_sweep"]:
        _, _, ev_ly = count_vehicles(A, B, dict(cfg, line_y=ly), ids, small_shape, size)
        sweep.append({"line_y": ly, "tuning_count": len(ev_ly)})
    with open(tdir / "line_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["line_y", "tuning_count"])
        w.writeheader()
        w.writerows(sweep)
    figures.slit_scan_plot(full[: first_eval - 1, cfg["line_y"], :], 1,
                           tdir / "slit_scan_tuning.png", events)
    return {"tuning_count": len(events), "events": events, "line_sweep": sweep}


def evaluate(name, A, B, cfg, ev, out):
    """Run the pipeline on the evaluation frames and score it.

    Args:
        name: Method label, used for the counts CSV.
        ev: Dict with ids, small_shape, size, gts (list) and manual (list).

    Returns:
        (scores, masks, assigned, events).
    """
    t0 = time.perf_counter()
    masks, assigned, events = count_vehicles(A, B, cfg, ev["ids"], ev["small_shape"], ev["size"])
    seconds = time.perf_counter() - t0
    with open(out / "counts" / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "track_id", "x"])
        w.writeheader()
        w.writerows(events)
    count = match_counts([(e["frame"], e["x"]) for e in events], ev["manual"])
    scores = {"pixel": pixel_metrics((masks[i] for i in ev["ids"]), ev["gts"]),
              "count": count, "pipeline_seconds_per_frame": seconds / len(ev["ids"])}
    return scores, masks, assigned, events


def save_events(path, events):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(events[0]) if events else ["frame", "x"])
        w.writeheader()
        w.writerows(events)


def e7_lane_loops(A, B, full, cfg, ev, out, name="lane_loops"):
    """E7: lane loops on one video, scored against the manual count."""
    lc = cfg["lane_loops"]
    ids = range(1, len(full) + 1)
    masks, _, _ = count_vehicles(A, B, cfg, ids, ev["small_shape"], ev["size"])
    band = np.stack([line_band(masks[f], cfg["line_y"], lc["band_half"]) for f in ids])
    loops, events = lane_count(band, lc)  # lajur dari semua frame, tanpa label
    events = [e for e in events if ev["ids"][0] <= e["frame"] <= ev["ids"][-1]]
    save_events(out / "counts" / f"{name}.csv", events)
    return {"loops": [list(map(int, l)) for l in loops],
            "count": match_counts([(e["frame"], e["x"]) for e in events], ev["manual"])}


def false_x(path, count, first, last):
    """x of every program count with no manual match, to see where false counts sit."""
    with open(path) as f:
        xs = [float(e["x"]) for e in csv.DictReader(f) if first <= int(e["frame"]) <= last]
    hit = {i for i, _ in count["matched"]}
    return [x for i, x in enumerate(xs) if i not in hit]


def e8_other_videos(cfg, out):
    """E8: same frozen settings on other CDnet videos. Only the line position is new."""
    res = {}
    for v in cfg["extra_videos"]:
        root, name = v["data_dir"], v["name"]
        manual = data.load_manual_count(v["manual_count"]) if Path(v["manual_count"]).exists() else []
        if not manual:
            print(f"{v['manual_count']} belum ada: {name} dilewati")
            continue
        size = data.work_size(root)
        full = data.load_frames(root, size)
        A = video_matrix(data.resize_frames(full, (size[0] // 2, size[1] // 2)))
        U, sigma, _ = svd_via_eigh(A)
        first, last = v.get("eval_range", data.load_temporal_roi(root))
        ids = list(range(first, last + 1))
        manual = [m for m in manual if first <= m[0] <= last]
        vcfg = dict(cfg, line_y=round(v["line"] * size[1]))
        ev = {"ids": ids, "small_shape": (size[1] // 2, size[0] // 2), "size": size, "manual": manual,
              "gts": [data.load_groundtruth(root, f, size) for f in ids]}
        B1 = lowrank_background(A, U, 1)
        r = {"frames": len(full), "evaluation_range": [first, last], "manual": len(manual),
             "manual_sha256": hashlib.sha256(Path(v["manual_count"]).read_bytes()).hexdigest(),
             "line_y": vcfg["line_y"], "size": list(size), "energy_k1": energy(sigma, 1)}
        r["svd_k1"] = evaluate(f"{name}_svd_k1", A, B1, vcfg, ev, out)[0]
        r["median"] = evaluate(f"{name}_median", A, median_background(A), vcfg, ev, out)[0]
        r["lane_loops"] = e7_lane_loops(A, B1, full, vcfg, ev, out, f"{name}_lane_loops")
        for key in ("svd_k1", "median", "lane_loops"):
            r[key]["false_x"] = false_x(out / "counts" / f"{name}_{key}.csv", r[key]["count"], first, last)
        res[name] = r
    return res


def brightness_gain(n, amplitude, period):
    """g_j = 1 + a sin(2 pi j / period) for frame numbers j = 1..n."""
    j = np.arange(1, n + 1)
    return 1 + amplitude * np.sin(2 * np.pi * j / period)


def backgrounds(A, U, cfg):
    """Mean, median and SVD (chosen k) backgrounds, with build time."""
    out = {}
    for name, fn in [("mean", mean_background), ("median", median_background),
                     (f"svd_k{cfg['chosen_k']}", lambda M: lowrank_background(M, U, cfg["chosen_k"]))]:
        t0 = time.perf_counter()
        out[name] = (fn(A), time.perf_counter() - t0)
    return out


def failure_cases(name, full, masks, assigned, events, ev, cfg, out):
    """Save an annotated frame and mask for every count error of one method."""
    fdir = out / "failures"
    fdir.mkdir(exist_ok=True)
    m = match_counts([(e["frame"], e["x"]) for e in events], ev["manual"])
    hit_p = {i for i, _ in m["matched"]}
    hit_m = {j for _, j in m["matched"]}
    cases = [("fp", e["frame"], e["x"]) for i, e in enumerate(events) if i not in hit_p]
    cases += [("fn", f, x) for j, (f, x) in enumerate(ev["manual"]) if j not in hit_m]
    done = np.searchsorted([e["frame"] for e in events], ev["ids"], side="right")
    first = ev["ids"][0]
    for kind, f, x in sorted(cases, key=lambda c: c[1]):
        img = figures.draw_tracking(full[f - 1], assigned[f], cfg["line_y"], done[f - first])
        figures.image_grid([img[:, :, ::-1], masks[f].astype(np.uint8) * 255],
                           [f"{kind.upper()} frame {f}, x={x:.0f}", f"Mask {f}"],
                           fdir / f"{name}_{kind}_{f}.png", cols=2)
    return [{"type": k, "frame": f, "x": round(x, 1)} for k, f, x in sorted(cases, key=lambda c: c[1])]


WORKED_A = np.array([[100, 100, 100, 100], [50, 50, 200, 50], [80, 80, 80, 80]], dtype=np.float64)


def worked_example(threshold=40):
    """The 3x4 example used in the paper (rows = pixels, columns = frames)."""
    U, sigma, _ = svd_via_eigh(WORKED_A)
    B1 = lowrank_background(WORKED_A, U, 1)
    D = np.abs(WORKED_A - B1)
    fg = [[int(i), int(j)] for i, j in zip(*np.nonzero(D > threshold))]
    return {"A": WORKED_A.tolist(), "G": (WORKED_A.T @ WORKED_A).tolist(),
            "sigma": sigma.tolist(), "E1": energy(sigma, 1), "u1": U[:, 0].tolist(),
            "B1": B1.tolist(), "D": D.tolist(), "threshold": threshold, "foreground": fg}


WORDS = {1: "One", 3: "Three", 10: "Ten", 30: "Thirty"}


def macro_name(cond, method):
    if method.startswith("svd_k"):
        method = "SvdK" + WORDS[int(method[5:])]
    return ("N" if cond == "normal" else "B") + method[0].upper() + method[1:]


def write_paper_numbers(summary, cfg, path):
    """LaTeX macros for every number the paper quotes, so the text cannot drift from results."""
    d, e1, e6, we = summary["dataset"], summary["e1"], summary["e6"], summary["worked_example"]
    first, last = d["evaluation_range"]
    m = {
        "NFrames": d["frames"], "FrameW": d["original_size"][0], "FrameH": d["original_size"][1],
        "SvdW": d["svd_size"][0], "SvdH": d["svd_size"][1], "NPix": d["svd_size"][0] * d["svd_size"][1],
        "EvalFirst": first, "EvalLast": last, "NEval": last - first + 1, "NTune": first - 1,
        "SigmaOne": f"{e1['sigma_top'][0]:,.0f}", "SigmaTwo": f"{e1['sigma_top'][1]:,.0f}",
        "SigmaRatio": f"{e1['sigma_top'][0] / e1['sigma_top'][1]:.1f}",
        "SvdRelErr": f"{e1['max_relative_error_top10']:.1e}",
        "OrthErr": f"{e1['max_orthogonality_error_top10']:.1e}",
        "ManualCount": summary["manual_count"]["vehicles"],
        "SvdSeconds": f"{e6['svd_eigh_seconds']:.2f}", "NumpySvdSeconds": f"{e1['numpy_svd_seconds']:.2f}",
        "SvdMsPerFrame": f"{1000 * e6['svd_eigh_seconds_per_frame']:.2f}",
        "BackgroundSeconds": f"{e6['background_seconds']:.3f}",
        "PipelineMsPerFrame": f"{1000 * e6['pipeline_seconds_per_frame']:.2f}",
        "TotalMsPerFrame": f"{1000 * (e6['svd_eigh_seconds_per_frame'] + e6['pipeline_seconds_per_frame']):.2f}",
        "BAmp": cfg["brightness_amplitude"], "BPeriod": cfg["brightness_period"],
        "BFigFrame": cfg["brightness_figure_frame"], "BFigGain": f"{summary['brightness_figure_gain']:.2f}",
        "BEnergyOne": f"{100 * summary['e4']['energy_k1']:.2f}",
        "FigFrame": cfg["figure_frame"], "TuneCount": summary["tuning"]["tuning_count"],
        "WeSigmaOne": f"{we['sigma'][0]:.2f}", "WeSigmaTwo": f"{we['sigma'][1]:.2f}",
        "WeEOne": f"{we['E1']:.4f}", "WeT": we["threshold"],
        "WeDiff": f"{we['D'][we['foreground'][0][0]][we['foreground'][0][1]]:.1f}",
    }
    def bmat(M, fmt):
        return "\\begin{bmatrix}" + " \\\\ ".join(" & ".join(fmt.format(x) for x in r) for r in M) + "\\end{bmatrix}"

    m["WeAMatrix"] = bmat(we["A"], "{:.0f}")
    m["WeGMatrix"] = bmat(we["G"], "{:.0f}")
    m["WeBMatrix"] = bmat(we["B1"], "{:.1f}")
    m["WeDMatrix"] = bmat(we["D"], "{:.1f}")
    m["WeUOne"] = bmat([[x] for x in np.abs(we["u1"])], "{:.3f}")  # tanda u1 bebas
    m["WeLambdaOne"] = f"{we['sigma'][0] ** 2:,.0f}"
    m["WeLambdaTwo"] = f"{we['sigma'][1] ** 2:,.0f}"
    for k, v in e1["energy_at_ranks"].items():
        m["Energy" + WORDS[int(k)]] = f"{100 * v:.2f}"
    for k in ("chosen_k", "threshold", "min_area", "max_distance", "max_missing", "line_y"):
        m["P" + "".join(w.capitalize() for w in k.split("_"))] = cfg[k]
    for row in summary["tuning"]["line_sweep"]:
        m["Sweep" + str(row["line_y"]).translate(str.maketrans("0123456789", "ABCDEFGHIJ"))] = row["tuning_count"]
    for cond, key in (("normal", "e2"), ("normal", "e3"), ("brightness", "e4")):
        for name, sc in summary[key].items():
            if not isinstance(sc, dict):
                continue
            n, p, c = macro_name(cond, name), sc["pixel"], sc["count"]
            m.update({n + "PixP": f"{p['precision']:.3f}", n + "PixR": f"{p['recall']:.3f}",
                      n + "PixF": f"{p['f1']:.3f}", n + "Prog": c["program"], n + "TP": c["tp"],
                      n + "FP": c["fp"], n + "FN": c["fn"], n + "CntP": f"{c['precision']:.3f}",
                      n + "CntR": f"{c['recall']:.3f}", n + "CntF": f"{c['f1']:.3f}",
                      n + "RelErr": f"{100 * c['relative_error']:.1f}"})
    def cnt(n, c):
        m.update({n + "Prog": c["program"], n + "TP": c["tp"], n + "FP": c["fp"], n + "FN": c["fn"],
                  n + "CntF": f"{c['f1']:.3f}"})

    cnt("LoopHighway", summary["e7"]["highway"]["count"])
    for name, r in summary["e8"].items():
        n = name[0].upper() + name[1:]
        m.update({n + "Manual": r["manual"], n + "EvalFirst": r["evaluation_range"][0],
                  n + "EvalLast": r["evaluation_range"][1], n + "LineY": r["line_y"],
                  n + "H": r["size"][1], n + "EnergyOne": f"{100 * r['energy_k1']:.2f}"})
        for k, key in (("Svd", "svd_k1"), ("Median", "median")):
            m[n + k + "PixF"] = f"{r[key]['pixel']['f1']:.3f}"
            m[n + k + "PixP"] = f"{r[key]['pixel']['precision']:.3f}"
            m[n + k + "PixR"] = f"{r[key]['pixel']['recall']:.3f}"
            m[n + k + "FPLeft"] = sum(x < 0.15 * r["size"][0] for x in r[key]["false_x"])
            cnt(n + k, r[key]["count"])
        cnt(n + "Loop", r["lane_loops"]["count"])
        m[n + "LoopFPLeft"] = sum(x < 0.15 * r["size"][0] for x in r["lane_loops"]["false_x"])
    lines = ["% generated by run_experiments.py, do not edit"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    path.write_text("\n".join(lines) + "\n")


def write_latex_table(summary, cfg, path):
    """Table VII rows as LaTeX."""
    label = {"mean": "Mean", "median": "Median"}
    rows = [("Normal", n, s) for n, s in summary["e2"].items()]
    rows += [("Normal", n, s) for n, s in summary["e3"].items() if n not in summary["e2"]]
    rows += [("Changed", n, s) for n, s in summary["e4"].items() if isinstance(s, dict)]
    out = []
    for cond, n, s in rows:
        name = label.get(n, f"SVD $k={n[5:]}$")
        p, c = s["pixel"], s["count"]
        out.append(f"{cond} & {name} & {p['precision']:.3f} & {p['recall']:.3f} & {p['f1']:.3f} & "
                   f"{c['program']} & {c['tp']} & {c['fp']} & {c['fn']} & {c['f1']:.3f} \\\\")
    path.write_text("\n".join(out) + "\n")


def write_video_table(summary, cfg, path):
    """Rows of the per-video table: blob counts (SVD k=1, median) and lane loops."""
    vids = [("highway", summary["manual_count"]["vehicles"], summary["e2"]["svd_k1"],
             summary["e3"]["median"], summary["e7"]["highway"])]
    vids += [(n, r["manual"], r["svd_k1"], r["median"], r["lane_loops"]) for n, r in summary["e8"].items()]
    out = []
    for name, man, svd, med, loop in vids:
        cells = [f"\\emph{{{name}}}", str(man), f"{svd['pixel']['f1']:.3f}", f"{med['pixel']['f1']:.3f}"]
        for c in (svd["count"], med["count"], loop["count"]):
            cells.append(f"{c['tp']}/{c['fp']}/{c['fn']}")
            cells.append(f"{c['f1']:.3f}")
        out.append(" & ".join(cells) + " \\\\")
    path.write_text("\n".join(out) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json")
    cfg = json.loads(Path(parser.parse_args().config).read_text())
    out = Path(cfg["results_dir"])
    (out / "counts").mkdir(parents=True, exist_ok=True)

    root = cfg["data_dir"]
    first, last = data.load_temporal_roi(root)
    full = data.load_frames(root)
    frames = data.resize_frames(full, cfg["svd_size"])
    small_shape = frames.shape[1:]
    dataset = {
        "frames": int(len(frames)),
        "original_size": list(data.frame_size(root)),
        "svd_size": cfg["svd_size"],
        "evaluation_range": [first, last],
    }
    print("Dataset:", dataset)

    A = video_matrix(frames)
    t0 = time.perf_counter()
    U, sigma, _ = svd_via_eigh(A)
    svd_time = time.perf_counter() - t0

    summary = {"dataset": dataset, "frozen_settings": {k: cfg[k] for k in (
        "chosen_k", "threshold", "min_area", "max_distance", "max_missing", "line_y", "lane_loops")}}
    summary["e1"] = e1_singular_values(A, U, sigma, cfg, out)
    summary["e1"]["sigma_top"] = sigma[:10].tolist()
    summary["worked_example"] = worked_example()
    background_preview(A, U, cfg, small_shape, out)

    B = lowrank_background(A, U, cfg["chosen_k"])
    summary["tuning"] = tuning_preview(A, B, full, cfg, small_shape, out)

    # tanpa tanda hitungan program, buat manual count
    figures.slit_scan_plot(full[first - 1:last, cfg["line_y"], :], first, out / "slit_scan.png")

    ids = list(range(first, last + 1))
    manual = data.load_manual_count(cfg["manual_count"])
    if not manual:
        print("manual_count.csv kosong: evaluasi dilewati")
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        return
    ev = {"ids": ids, "small_shape": small_shape, "size": (full.shape[2], full.shape[1]),
          "gts": [data.load_groundtruth(root, f) for f in ids], "manual": manual}
    summary["manual_count"] = {"vehicles": len(manual), "sha256": hashlib.sha256(
        Path(cfg["manual_count"]).read_bytes()).hexdigest()}
    chosen = f"svd_k{cfg['chosen_k']}"
    fig_f = cfg["figure_frame"]

    # E2: rank
    e2, fig3 = {}, []
    for k in cfg["ranks"]:
        Bk = lowrank_background(A, U, k)
        e2[f"svd_k{k}"], masks, assigned, events = evaluate(f"svd_k{k}", A, Bk, cfg, ev, out)
        e2[f"svd_k{k}"]["energy"] = energy(sigma, k)
        if k in (1, 10):
            fig3 += [Bk[:, fig_f - 1].reshape(small_shape).clip(0, 255),
                     masks[fig_f].astype(np.uint8) * 255]
        if k == cfg["chosen_k"]:
            summary["e5_failures"] = failure_cases(chosen, full, masks, assigned, events,
                                                   ev, cfg, out)
            done = lambda f: sum(e["frame"] <= f for e in events)  # noqa: E731
            imgs, labels = [], []
            for f in cfg["failure_figure_frames"]:
                img = figures.draw_tracking(full[f - 1], assigned[f], cfg["line_y"], done(f))
                imgs += [img[:, :, ::-1], masks[f].astype(np.uint8) * 255]
                labels += [f"({chr(97 + len(imgs) // 2 - 1)}) Frame {f}", f"Mask {f}"]
            figures.image_grid(imgs, labels, out / "fig_failures.png", cols=2)
            img = figures.draw_tracking(full[fig_f - 1], assigned[fig_f], cfg["line_y"], done(fig_f))
            figures.image_grid([img[:, :, ::-1]], [f"Frame {fig_f}"], out / "fig_tracking.png", cols=1)
    summary["e2"] = e2
    figures.image_grid([full[fig_f - 1]] + fig3,
                       [f"Frame {fig_f}", "Background k=1", "Mask k=1", "Background k=10", "Mask k=10"],
                       out / "fig_rank_masks.png", cols=5)

    # E3: baselines, normal light
    e3 = {}
    for name, (Bm, build) in backgrounds(A, U, cfg).items():
        e3[name] = e2[name] if name == chosen else evaluate(name, A, Bm, cfg, ev, out)[0]
        e3[name]["background_seconds"] = build
    summary["e3"] = e3

    # E4: synthetic brightness change, same frames otherwise
    g = brightness_gain(len(full), cfg["brightness_amplitude"], cfg["brightness_period"])
    full4 = np.stack([np.clip(f * gj, 0, 255).astype(np.uint8) for f, gj in zip(full, g)])
    A4 = video_matrix(data.resize_frames(full4, cfg["svd_size"]))
    U4, sigma4, _ = svd_via_eigh(A4)
    e4, fig4 = {"energy_k1": energy(sigma4, 1)}, []
    bf = cfg["brightness_figure_frame"]
    for name, (Bm, _) in backgrounds(A4, U4, cfg).items():
        e4[name], masks, _, _ = evaluate(f"brightness_{name}", A4, Bm, cfg, ev, out)
        if name in ("median", chosen):
            fig4.append(masks[bf].astype(np.uint8) * 255)
    summary["e4"] = e4
    summary["brightness_figure_gain"] = float(g[bf - 1])
    gt_bf = (ev["gts"][bf - first] == 255).astype(np.uint8) * 255
    figures.image_grid([full4[bf - 1], gt_bf] + fig4,
                       [f"Frame {bf} (gain {g[bf - 1]:.2f})", "Ground truth", "Median mask",
                        f"SVD k={cfg['chosen_k']} mask"], out / "fig_brightness_masks.png", cols=4)

    # E7: lane loops
    summary["e7"] = {"highway": e7_lane_loops(A, lowrank_background(A, U, cfg["chosen_k"]),
                                              full, cfg, ev, out)}
    summary["e8"] = e8_other_videos(cfg, out)

    # E6: runtime
    summary["e6"] = {"svd_eigh_seconds": svd_time, "svd_eigh_seconds_per_frame": svd_time / len(frames),
                     "background_seconds": e3[chosen]["background_seconds"],
                     "pipeline_seconds_per_frame": e2[chosen]["pipeline_seconds_per_frame"]}

    write_table(summary, out / "metrics_table.csv")
    write_paper_numbers(summary, cfg, out / "paper_numbers.tex")
    write_latex_table(summary, cfg, out / "table_metrics.tex")
    write_video_table(summary, cfg, out / "table_videos.tex")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    with open(out / "metrics_table.csv") as f:
        print(f.read())


def write_table(summary, path):
    """One row per method and lighting condition, for Table VII."""
    rows = [("normal", n, s) for n, s in summary["e2"].items()]
    rows += [("normal", n, s) for n, s in summary["e3"].items() if n not in summary["e2"]]
    rows += [("brightness", n, s) for n, s in summary["e4"].items() if isinstance(s, dict)]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "method", "pixel_precision", "pixel_recall", "pixel_f1",
                    "program_count", "manual_count", "count_tp", "count_fp", "count_fn",
                    "count_precision", "count_recall", "count_f1", "count_relative_error"])
        for cond, name, s in rows:
            p, c = s["pixel"], s["count"]
            w.writerow([cond, name] + [f"{p[k]:.4f}" for k in ("precision", "recall", "f1")]
                       + [c[k] for k in ("program", "manual", "tp", "fp", "fn")]
                       + [f"{c[k]:.4f}" for k in ("precision", "recall", "f1", "relative_error")])


if __name__ == "__main__":
    main()
