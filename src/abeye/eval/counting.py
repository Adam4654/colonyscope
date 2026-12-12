"""Evaluate the counting model.

What we really care about is "is the count right", so the main metrics are counting errors, not detection mAP:
  MAE   mean absolute error = how many colonies off per plate on average
  RMSE  more sensitive to large errors
  Bias  mean signed error; positive = overcounting overall, negative = undercounting overall
  Relative error  |error| / true count, a fairer comparison between crowded and sparse plates

The confidence threshold conf decides "how sure counts as a colony": a low threshold overcounts, a high one undercounts.
So first pick the threshold with the lowest MAE on val, then report test results with it (never pick it on test).

A single overall MAE hides problems, so it is also broken down along three dimensions:
  - background / imaging condition (bright / dark / vague / lower-resolution)
  - colony density (sparse and crowded plates are completely different in difficulty)
  - main species (some colonies are small and pale, easier to miss)
"""
from pathlib import Path

import numpy as np
import pandas as pd

DENSITY_BINS = [-1, 0, 10, 50, 150, 100000]
DENSITY_LABELS = ["0", "1-10", "11-50", "51-150", ">150"]


def collect_predictions(weights, yolo_dir, split, imgsz, device=None, nms_iou=0.7):
    """Run inference once on every image of a split and record the confidence of every box.
    Changing the threshold later only means counting boxes >= threshold, no re-inference.
    nms_iou: during NMS, when two boxes overlap more than this, only one is kept (Ultralytics default 0.7).
    Higher -> two touching colonies are less likely to be merged into one; lower -> fewer duplicate boxes."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    img_dir = Path(yolo_dir) / "images" / split
    lbl_dir = Path(yolo_dir) / "labels" / split
    images = sorted(img_dir.glob("*.jpg"))
    rows = []
    # Note: do not pass the whole list of image paths to predict at once. Ultralytics loads every image in the list into memory
    # as one batch (val has 253 images -> one batch of 253); a 6 GB GPU runs out of memory, and the batch argument has no effect on lists.
    # So predict one image at a time.
    for p in images:
        r = model.predict(str(p), imgsz=imgsz, conf=0.01, iou=nms_iou, max_det=1000, verbose=False,
                          device=device, rect=False)[0]
        # rect=False: use a square input like ONNX/TensorRT in deployment, so the threshold picked here also holds in deployment
        lbl = lbl_dir / f"{p.stem}.txt"
        n_true = sum(1 for line in lbl.read_text().splitlines() if line.strip()) if lbl.exists() else 0
        rows.append({"stem": p.stem, "true": n_true, "confs": r.boxes.conf.cpu().numpy()})
    return rows


def counts_at(rows, thr):
    return pd.DataFrame({"stem": [r["stem"] for r in rows],
                         "true": [r["true"] for r in rows],
                         "pred": [int((r["confs"] >= thr).sum()) for r in rows]})


def metrics(df):
    err = df["pred"] - df["true"]
    return pd.Series({
        "n": len(df),
        "MAE": err.abs().mean(),
        "RMSE": np.sqrt((err ** 2).mean()),
        "Bias": err.mean(),
        "RelErr%": (err.abs() / df["true"].clip(lower=1)).mean() * 100,
        "Exact%": (err == 0).mean() * 100,
    })


def pick_threshold(val_rows, grid=None):
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2) if grid is None else grid
    maes = [metrics(counts_at(val_rows, t))["MAE"] for t in grid]
    return float(grid[int(np.argmin(maes))]), list(zip(grid, maes))


def breakdown(df, meta):
    """Error tables grouped by background, density and main species. meta is splits.csv (with stem, background, main_class)."""
    d = df.merge(meta[["stem", "background", "main_class"]], on="stem", how="left")
    d["density"] = pd.cut(d["true"], DENSITY_BINS, labels=DENSITY_LABELS)
    out = {}
    for col in ["background", "density", "main_class"]:
        out[col] = d.groupby(col, observed=True).apply(metrics, include_groups=False).round(2)
    return d, out


def plot(d, thr_curve, best_thr, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    if thr_curve:
        g, m = zip(*thr_curve)
        ax[0].plot(g, m, marker="o")
        ax[0].set(xlabel="conf threshold", ylabel="val MAE", title="Threshold chosen on validation")
    else:
        ax[0].set_title(f"Fixed threshold {best_thr} (not re-tuned)")
    ax[0].axvline(best_thr, color="r", ls="--")

    mx = max(d["true"].max(), d["pred"].max(), 1)
    ax[1].scatter(d["true"], d["pred"], s=8, alpha=.5)
    ax[1].plot([0, mx], [0, mx], "r--")
    ax[1].set(xlabel="true count", ylabel="predicted count", title=f"Test, conf={best_thr}")

    err = d["pred"] - d["true"]
    ax[2].scatter(d["true"], err, s=8, alpha=.5); ax[2].axhline(0, color="r", ls="--")
    ax[2].set(xlabel="true count", ylabel="pred - true", title="Error grows with density?")
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "counting.png", dpi=120)
