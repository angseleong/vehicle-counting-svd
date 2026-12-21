"""Click tool for the manual count. The author clicks the centre of every streak.

Usage:
    python label_slit_scan.py --config config.json
    python label_slit_scan.py --video fluidHighway     (a video from extra_videos)

Controls:
    left click   add a vehicle at (x, frame)
    right click  remove the last vehicle on this panel
    f            show the original frame under the mouse, with the counting line
    n            next panel (also saves)
    q / close    save and quit
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src import data

PANEL = 125  # frame per panel
plt.rcParams["keymap.fullscreen"] = []  # f dipakai buat lihat frame


def load_rows(path):
    if not path.exists():
        return []
    with open(path) as f:
        return [(int(r["frame"]), float(r["x"]), r.get("note", "")) for r in csv.DictReader(f)]


def save_rows(path, rows):
    rows = sorted(rows)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["vehicle_id", "frame", "x", "note"])
        for i, (fr, x, note) in enumerate(rows, start=1):
            w.writerow([i, fr, round(x), note])
    print(f"Saved {len(rows)} vehicles to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--video", help="name of a video in extra_videos")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if args.video:
        v = next(v for v in cfg["extra_videos"] if v["name"] == args.video)
        root, size = v["data_dir"], data.work_size(v["data_dir"])
        line_y, out = round(v["line"] * size[1]), Path(v["manual_count"])
        full = data.load_frames(root, size)
    else:
        root, line_y = cfg["data_dir"], cfg["line_y"]
        out = Path(root).parent / "manual_count.csv"
        full = data.load_frames(root)
    first, last = data.load_temporal_roi(root)
    if args.video and "eval_range" in v:
        first, last = v["eval_range"]  # GT CDnet nggak dirilis untuk sisa frame
    rows = load_rows(out)
    strip = full[first - 1:last, line_y, :].astype(float)
    if args.video:
        # malam/gelap: kontras ditarik, piksel ground truth CDnet (255) diwarnai merah
        lo, hi = np.percentile(strip, [1, 99])
        g = np.clip((strip - lo) / max(hi - lo, 1), 0, 1)
        gt = np.stack([data.load_groundtruth(root, f, (full.shape[2], full.shape[1]))[line_y]
                       for f in range(first, last + 1)]) == 255
        strip = np.dstack([g, g, g])
        strip[gt] = 0.5 * strip[gt] + [0.5, 0, 0]
    else:
        strip = strip / 255

    starts = list(range(first, last + 1, PANEL))
    state = {"panel": 0}
    fig, ax = plt.subplots(figsize=(5, 9))

    def draw():
        ax.clear()
        f0 = starts[state["panel"]]
        f1 = min(f0 + PANEL - 1, last)
        ax.imshow(strip[f0 - first:f1 - first + 1], cmap="gray", vmin=0, vmax=1, aspect="auto",
                  extent=(0, full.shape[2], f1 + 0.5, f0 - 0.5), interpolation="nearest")
        for fr, x, _ in rows:
            if f0 <= fr <= f1:
                ax.plot(x, fr, "o", color="red", markersize=8, mfc="none", mew=2)
        ax.set_title(f"Panel {state['panel'] + 1}/{len(starts)}  frames {f0}-{f1}  "
                     f"total {len(rows)}\nklik kiri tambah, kanan hapus, f lihat frame, n next",
                     fontsize=8)
        ax.set_ylabel("Frame")
        ax.set_xlabel("x (pixel)")
        fig.canvas.draw_idle()

    def on_click(e):
        if e.inaxes is not ax or e.xdata is None:
            return
        f0 = starts[state["panel"]]
        if e.button == 1:
            rows.append((int(round(e.ydata)), e.xdata, ""))
        elif e.button == 3:
            here = [r for r in rows if f0 <= r[0] < f0 + PANEL]
            if here:
                rows.remove(here[-1])
        draw()

    def on_key(e):
        if e.key == "n":
            save_rows(out, rows)
            if state["panel"] + 1 < len(starts):
                state["panel"] += 1
                draw()
        elif e.key == "f" and e.inaxes is ax and e.ydata is not None:
            fr = int(round(e.ydata))
            img = cv2.imread(str(Path(root, "input", f"in{fr:06d}.jpg")))[:, :, ::-1].copy()
            y = round(line_y * img.shape[0] / full.shape[1])
            cv2.line(img, (0, y), (img.shape[1] - 1, y), (255, 0, 0), 2)
            f2, a2 = plt.subplots(figsize=(9, 6))
            a2.imshow(img, extent=(0, full.shape[2], full.shape[1], 0))
            a2.set_title(f"Frame {fr}  (garis merah = garis hitung)")
            f2.show()

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("close_event", lambda e: save_rows(out, rows))
    draw()
    plt.show()


if __name__ == "__main__":
    main()
