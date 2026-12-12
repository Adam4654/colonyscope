"""Entry script for evaluation.

    python scripts/evaluate.py counter    --weights runs/counter/yolo11n_lowres/weights/best.pt
    python scripts/evaluate.py classifier --weights runs/classifier/resnet18_lowres/best.pt

Results are saved in runs/eval/<counter|classifier>/: tables (csv), plots (png), and lists of the worst / misclassified samples.
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report

from abeye.config import PROJECT_ROOT, load_config


def eval_counter(args, data_cfg):
    from abeye.eval import counting as C

    out = PROJECT_ROOT / ("runs/eval/counter" + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    yolo_dir = data_cfg["paths"]["yolo_dir"]
    meta = pd.read_csv(data_cfg["paths"]["splits_csv"], dtype={"stem": str})

    if args.conf is None:
        print("1) Running inference on val to pick the confidence threshold ...")
        val = C.collect_predictions(args.weights, yolo_dir, "val", args.imgsz, args.device, args.nms_iou)
        thr, curve = C.pick_threshold(val)
        print(f"   Best threshold {thr} (val MAE {min(m for _, m in curve):.2f})")
    else:
        # For cross-condition tests, reuse the threshold picked earlier: in deployment you cannot re-pick a threshold for every new condition,
        # so this measures how much performance really drops when the imaging conditions change
        thr, curve = args.conf, None
        print(f"1) Using the given threshold {thr} (not re-tuned on val)")

    print("2) Evaluating on test ...")
    test = C.collect_predictions(args.weights, yolo_dir, "test", args.imgsz, args.device, args.nms_iou)
    df = C.counts_at(test, thr)
    print("\n== Test set overall ==")
    print(C.metrics(df).round(2).to_string())

    d, groups = C.breakdown(df, meta)
    for name, title in [("background", "By imaging condition"), ("density", "By colony density (true count)"), ("main_class", "By main species")]:
        print(f"\n== {title} ==")
        print(groups[name].to_string())
        groups[name].to_csv(out / f"by_{name}.csv")

    d["err"] = d["pred"] - d["true"]
    d.reindex(d["err"].abs().sort_values(ascending=False).index).to_csv(out / "test_counts.csv", index=False)
    C.plot(d, curve, thr, out)
    if curve is not None:  # only save a threshold we picked ourselves; export and hard mining use it
        (out / "threshold.txt").write_text(str(thr))
    print(f"\nResults in {out}")
    print("  test_counts.csv is sorted by error, largest first. Open the top images to see where the model fails (small colonies missed? touching colonies merged? reflections counted?)")
    print(f"  Draw the predicted boxes for one image: yolo predict model={args.weights} source=<image> conf={thr} max_det=1000 imgsz={args.imgsz}")


def eval_classifier(args, data_cfg):
    from abeye.eval import classification as K

    out = PROJECT_ROOT / ("runs/eval/classifier" + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    df, classes = K.predict_folder(args.weights, data_cfg["paths"]["crops_dir"], "test", workers=args.workers)
    meta = pd.read_csv(data_cfg["paths"]["splits_csv"], dtype={"stem": str})
    df = df.merge(meta[["stem", "background"]], on="stem", how="left")
    df["correct"] = df["true"] == df["pred"]

    print(f"Single-colony accuracy: {df['correct'].mean():.4f} ({len(df)} colonies)\n")
    print(classification_report(df["true"], df["pred"], labels=classes, digits=3, zero_division=0))

    print("== Accuracy by imaging condition ==")
    print(df.groupby("background")["correct"].agg(["mean", "count"]).round(4).to_string())

    acc, n = K.plate_vote(df)
    print(f"\nPlate-vote accuracy (single-species plates): {acc:.4f} ({n} plates)")

    cm = K.plot_confusion(df, classes, out / "confusion.png")
    print("\nMost common confusions (true -> predicted: count):")
    for t, p, c in K.top_confusions(cm, classes):
        print(f"  {t} -> {p}: {c}")

    wrong = df[~df["correct"]].sort_values("conf", ascending=False)
    wrong.to_csv(out / "misclassified.csv", index=False)
    print(f"\nResults in {out}")
    print("  misclassified.csv is sorted by model confidence, highest first: confident mistakes are often label errors or colonies that truly look alike; worth checking one by one")


def main():
    ap = argparse.ArgumentParser(description="Evaluate models")
    ap.add_argument("what", choices=["counter", "classifier"])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=1280, help="counting model: same as in training")
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--data-config", default="configs/data.yaml")
    ap.add_argument("--conf", type=float, default=None, help="counting: use this threshold directly instead of picking one on val (for cross-condition tests)")
    ap.add_argument("--nms-iou", type=float, default=0.7, help="counting: NMS IoU threshold (default 0.7), for testing touching colonies")
    ap.add_argument("--tag", default="", help="save results to runs/eval/<counter|classifier>_<tag> to avoid overwriting")
    args = ap.parse_args()
    args.weights = Path(args.weights)
    if not args.weights.is_absolute():
        args.weights = PROJECT_ROOT / args.weights
    data_cfg = load_config(args.data_config)
    eval_counter(args, data_cfg) if args.what == "counter" else eval_classifier(args, data_cfg)


if __name__ == "__main__":
    main()
