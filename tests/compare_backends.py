"""Check whether the PyTorch / ONNX Runtime / TensorRT backends give the same output.

    python tests/compare_backends.py --n 50                # use the first 50 test images
    python tests/compare_backends.py --n 50 --backends pt onnx   # before TensorRT has been built

With PyTorch as the reference, report for each backend:
  - share of images with exactly the same count, and the max count difference (with FP16, boxes near the threshold may add or lose one)
  - among colonies detected by both, the share with the same class
  - average time per image (detection / classification); the first image has warm-up overhead and is excluded
"""
import argparse
import time

import numpy as np
import pandas as pd

from abeye.config import load_config
from abeye.infer import ColonyPipeline


def match_boxes(a, b, iou_thr=0.5):
    """Greedily match two sets of boxes by IoU; returns a list of matched index pairs [(i, j), ...]."""
    if len(a) == 0 or len(b) == 0:
        return []
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    iou = inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)
    pairs, used = [], set()
    for i in np.argsort(-iou.max(1)):
        j = int(iou[i].argmax())
        if iou[i, j] >= iou_thr and j not in used:
            pairs.append((int(i), j)); used.add(j)
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--backends", nargs="+", default=["pt", "onnx", "trt"])
    ap.add_argument("--data-config", default="configs/data.yaml")
    args = ap.parse_args()

    splits = pd.read_csv(load_config(args.data_config)["paths"]["splits_csv"], dtype={"stem": str})
    images = splits[splits["split"] == "test"]["image"].head(args.n).tolist()

    results = {}
    for be in args.backends:
        print(f"Running backend {be} ...")
        pipe = ColonyPipeline(be)
        results[be] = []
        for p in images:
            results[be].append(pipe(p))
        del pipe
        time.sleep(1)

    ref = results["pt"]
    rows = []
    for be, res in results.items():
        cnt_diff = np.array([r["count"] - q["count"] for r, q in zip(res, ref)])
        agree, total = 0, 0
        for r, q in zip(res, ref):
            for i, j in match_boxes(r["boxes"], q["boxes"]):
                total += 1
                agree += int(r["labels"][i] == q["labels"][j])
        rows.append({
            "backend": be,
            "count_exact%": (cnt_diff == 0).mean() * 100,
            "count_max_diff": int(np.abs(cnt_diff).max()),
            "class_agree%": agree / max(total, 1) * 100,
            "detect_ms": np.mean([r["time_ms"]["detect"] for r in res[1:]]),
            "classify_ms": np.mean([r["time_ms"]["classify"] for r in res[1:]]),
        })
    print(f"\nWith pt as reference, {len(images)} test images:")
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
