"""Hard example mining entry. Run in this order:

  1) On the training set, find the images where the model makes the most errors, and draw them:
     python scripts/hard_mining.py mine --weights runs/counter/yolo11n_quick/weights/best.pt --data-config configs/data_quick.yaml
  2) Build a new training list (oversampled hard examples + empty-plate negatives):
     python scripts/hard_mining.py build --data-config configs/data_quick.yaml
  3) Continue training on the new list (fine-tune from the previous best model):
     python scripts/train.py counter --config configs/counter_hard.yaml
  4) Measure false positives on empty plates that were not used in training:
     python scripts/hard_mining.py empty-test --weights <run once for the old model and once for the new one>

Finally, use evaluate.py to compare MAE before and after mining on the same test set.
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd

from abeye.config import PROJECT_ROOT, load_config

OUT = PROJECT_ROOT / "runs/hard_mining"

# From data/AGAR/AGAR_id_list.md: id ranges of the empty plates in each subset
EMPTY_RANGES = {
    "lower_resolution": (12732, 12993),
    "higher_resolution": (1, 308),       # bright; dark is 2089-2711
    "vague": (11738, 11760),
}


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _conf(args):
    if args.conf is not None:
        return args.conf
    f = PROJECT_ROOT / "runs/eval/counter/threshold.txt"
    return float(f.read_text()) if f.exists() else 0.25


def _empty_stems(data_cfg):
    lo, hi = EMPTY_RANGES[data_cfg["split"]["subset"]]
    stems = [str(i) for i in range(lo, hi + 1)]
    # A fixed half goes to training as negatives, the other half is kept to measure false positives; no overlap
    return stems[::2], stems[1::2]


def cmd_mine(args, data_cfg):
    from abeye.data.hard_mining import draw_errors, mine

    conf = _conf(args)
    # Mining for training must use the train split. --split val/test is only for measuring
    # box-level precision/recall; never feed test images back into training.
    split = args.split
    print(f"Running inference on the {split} split (confidence threshold {conf}) ...")
    df, details = mine(_abs(args.weights), data_cfg["paths"]["yolo_dir"], split, args.imgsz, conf,
                       iou_thr=args.iou)
    # The ranking decides "who is a hard example":
    #   errors        = FN + FP, includes localization errors (box off but count right)
    #   abs_count_err = |predicted count - true count|, only whether the count is right, matching the final goal (counting)
    df = df.sort_values([args.rank_by, "errors"], ascending=False).reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{split}_mining.csv", index=False)

    tot = df[["TP", "FP", "FN", "loc", "miss", "false"]].sum()
    print(f"\nSplit '{split}', {len(df)} images (match IoU >= {args.iou}): TP {tot.TP}, FP {tot.FP}, FN {tot.FN}")
    print(f"  Box precision {tot.TP / max(tot.TP + tot.FP, 1):.4f}, box recall {tot.TP / max(tot.TP + tot.FN, 1):.4f}")
    print(f"  Localization errors among them (same colony, box misaligned, counted as 1 FN + 1 FP): {tot['loc']} pairs")
    print(f"  Excluding localization errors: real misses {tot.miss}, real false detections {tot.false}")
    print(f"Images with 0 errors: {(df['errors'] == 0).mean() * 100:.1f}%; images with exactly the right count: {(df['abs_count_err'] == 0).mean() * 100:.1f}%")
    k = max(1, int(len(df) * 0.1))
    col = args.rank_by
    print(f"Ranked by {col}, the hardest 10% ({k} images) account for {df[col].head(k).sum() / max(df[col].sum(), 1) * 100:.1f}% of all {col}")

    meta = pd.read_csv(data_cfg["paths"]["splits_csv"], dtype={"stem": str})[["stem", "main_class"]]
    m = df.merge(meta, on="stem", how="left")
    print("\nMean errors per image by main species:")
    print(m.groupby("main_class")[["miss", "false", "loc", "abs_count_err"]].mean().round(2).to_string())

    vis = OUT / ("worst" if split == "train" else f"worst_{split}")
    shutil.rmtree(vis, ignore_errors=True)  # clear the images drawn last time
    vis.mkdir()
    for _, r in df.head(args.vis).iterrows():
        draw_errors(r["image"], details[r["stem"]],
                    vis / f"{r['stem']}_cnt{r['count_err']:+d}_miss{r['miss']}_false{r['false']}_loc{r['loc']}.jpg")
    print(f"\nThe {args.vis} images with the most errors are drawn in {vis} (green=correct, red=miss, yellow=false detection)")
    print("Check them one by one: is the model wrong, or is the annotation missing/wrong? Write your conclusions in NOTES.md")


def cmd_build(args, data_cfg):
    from abeye.data.hard_mining import add_backgrounds

    yolo_dir = Path(data_cfg["paths"]["yolo_dir"])
    df = pd.read_csv(OUT / "train_mining.csv", dtype={"stem": str})
    n_hard = int(len(df) * args.top)
    hard = df.head(n_hard)
    hard = hard[hard["errors"] > 0]
    print("(hard examples are selected by the ranking used in mine; see the order of train_mining.csv)")

    train_imgs = sorted((yolo_dir / "images/train").glob("*.jpg"))
    lines = [p.as_posix() for p in train_imgs]
    for _ in range(args.repeat - 1):  # repeat hard examples repeat-1 more times (they are already in once)
        lines += [Path(p).as_posix() for p in hard["image"]]

    bg_train, _ = _empty_stems(data_cfg)
    bg = add_backgrounds(bg_train[:args.backgrounds], data_cfg["paths"]["agar_dataset"], yolo_dir,
                         "train_bg", data_cfg["yolo"]["max_side"])
    lines += [p.as_posix() for p in bg]

    (yolo_dir / "train_hard.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    base = (yolo_dir / "data.yaml").read_text(encoding="utf-8")
    (yolo_dir / "data_hard.yaml").write_text(base.replace("train: images/train", "train: train_hard.txt"),
                                             encoding="utf-8")
    print(f"Original training set {len(train_imgs)} images; hard examples {len(hard)} x{args.repeat}; empty-plate negatives {len(bg)}")
    print(f"New training list has {len(lines)} lines: {yolo_dir / 'train_hard.txt'}")
    print(f"New data config: {yolo_dir / 'data_hard.yaml'} (val/test unchanged)")


def cmd_empty_test(args, data_cfg):
    from ultralytics import YOLO

    _, bg_test = _empty_stems(data_cfg)
    ds = Path(data_cfg["paths"]["agar_dataset"])
    imgs = [str(ds / f"{s}.jpg") for s in bg_test if (ds / f"{s}.jpg").exists()]
    if not imgs:
        raise SystemExit("No empty-plate images found; check subset and the agar_dataset path in data.yaml")
    conf = _conf(args)
    model = YOLO(str(_abs(args.weights)))
    # Predict one image at a time (a whole list passed to predict is treated as one huge batch)
    counts = [len(model.predict(p, imgsz=args.imgsz, conf=conf, max_det=1000, verbose=False, rect=False)[0].boxes)
              for p in imgs]
    s = pd.Series(counts)
    print(f"{len(imgs)} empty plates not used in training (threshold {conf}):")
    print(f"  Mean false positives per plate {s.mean():.2f}; plates with no false positives {(s == 0).mean() * 100:.1f}%; worst plate {s.max()} false positives")


def main():
    ap = argparse.ArgumentParser(description="Hard example mining")
    ap.add_argument("--data-config", default="configs/data_quick.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mine")
    m.add_argument("--weights", required=True)
    m.add_argument("--imgsz", type=int, default=1280)
    m.add_argument("--conf", type=float, default=None, help="default: the threshold picked by evaluate.py")
    m.add_argument("--vis", type=int, default=30, help="how many of the worst images to draw")
    m.add_argument("--iou", type=float, default=0.5, help="a prediction and an annotation are the same colony only if IoU >= this value")
    m.add_argument("--rank-by", default="abs_count_err", choices=["abs_count_err", "errors"],
                   help="select hard examples by count error or by FN+FP")
    m.add_argument("--split", default="train", choices=["train", "val", "test"],
                   help="train for mining; val/test only to measure box precision/recall")
    b = sub.add_parser("build")
    b.add_argument("--top", type=float, default=0.2, help="fraction of images with the most errors to treat as hard examples")
    b.add_argument("--repeat", type=int, default=3, help="how many times each hard example appears in the new training set")
    b.add_argument("--backgrounds", type=int, default=100, help="how many empty-plate negatives to add")
    e = sub.add_parser("empty-test")
    e.add_argument("--weights", required=True)
    e.add_argument("--imgsz", type=int, default=1280)
    e.add_argument("--conf", type=float, default=None)
    # Allow --data-config before or after the subcommand
    for p in (m, b, e):
        p.add_argument("--data-config", default=argparse.SUPPRESS)
    args = ap.parse_args()
    data_cfg = load_config(args.data_config)
    {"mine": cmd_mine, "build": cmd_build, "empty-test": cmd_empty_test}[args.cmd](args, data_cfg)


if __name__ == "__main__":
    main()
