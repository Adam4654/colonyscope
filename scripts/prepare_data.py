"""Entry script for data preparation. Each subcommand does one thing; run them in order:

    python scripts/prepare_data.py stats     # 1. statistics for the whole dataset
    python scripts/prepare_data.py vis 5000 12000 17000   # 2. draw the boxes of these images to take a look
    python scripts/prepare_data.py split     # 3. split train/val/test -> datasets/splits.csv
    python scripts/prepare_data.py yolo      # 4. convert to YOLO format -> datasets/yolo/
    python scripts/prepare_data.py crops     # 5. crop colony images -> datasets/crops/

All paths and parameters are set in configs/data.yaml; use --config to point to another config file.
"""
import argparse
import sys
import time

import pandas as pd

from abeye.config import load_config
from abeye.data import load_sample, load_samples


def cmd_stats(cfg, args):
    from abeye.data.stats import print_report, summarize
    t = time.time()
    samples = load_samples(cfg["paths"]["agar_dataset"])
    print(f"Read {len(samples)} annotations in {time.time() - t:.0f} s\n")
    plates, boxes = summarize(samples)
    print_report(plates, boxes)
    out = cfg["paths"]["reports_dir"]
    out.mkdir(parents=True, exist_ok=True)
    plates.to_csv(out / "plates.csv", index=False)
    boxes.to_csv(out / "boxes.csv", index=False)
    print(f"\nDetails saved to {out} (can be opened in Excel)")


def cmd_vis(cfg, args):
    from abeye.data.visualize import draw_sample
    out = cfg["paths"]["reports_dir"] / "vis"
    out.mkdir(parents=True, exist_ok=True)
    for stem in args.stems:
        s = load_sample(cfg["paths"]["agar_dataset"] / f"{stem}.json")
        p = out / f"{stem}_{s.background}_{len(s.boxes)}boxes.jpg"
        draw_sample(s).save(p, quality=90)
        print("Saved", p)


def _per_subset(value, subset):
    """A cap can be one number for every subset, or a dict {subset: number} (missing subset = no cap)."""
    return value.get(subset, 0) if isinstance(value, dict) else (value or 0)


def cmd_split(cfg, args):
    from abeye.data.splits import make_splits
    c = cfg["split"]
    # subset can be one name or a list (mixed training). Each subset is split on its own with the same
    # seed, so its test set is identical to the one produced by a single-subset config.
    subsets = c["subset"] if isinstance(c["subset"], list) else [c["subset"]]
    parts = [make_splits(cfg["paths"]["agar_dataset"], cfg["paths"]["agar_lists"], sub,
                         c["test_fraction_of_val"], c["max_images"], c["seed"],
                         _per_subset(c.get("max_train_per_class", 0), sub),
                         _per_subset(c.get("max_val_per_class", 0), sub))
             for sub in subsets]
    df = pd.concat(parts, ignore_index=True)
    if len(subsets) > 1:
        print(df.pivot_table(index="background", columns="split", values="stem", aggfunc="count", fill_value=0), "\n")
    out = cfg["paths"]["splits_csv"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.pivot_table(index="main_class", columns="split", values="stem", aggfunc="count", fill_value=0))
    print(f"\n{len(df)} images in total, saved {out}")


def cmd_yolo(cfg, args):
    from abeye.data.to_yolo import convert
    df = pd.read_csv(cfg["paths"]["splits_csv"], dtype={"stem": str})
    y = cfg["yolo"]
    p = convert(df, cfg["paths"]["yolo_dir"], cfg["classes"], y["max_side"], y["single_class"])
    print("Done, YOLO config file:", p)


def cmd_crops(cfg, args):
    from abeye.data.crops import make_crops
    df = pd.read_csv(cfg["paths"]["splits_csv"], dtype={"stem": str})
    c = cfg["crops"]
    counts = make_crops(df, cfg["paths"]["crops_dir"], cfg["classes"], c["size"], c["pad"], c["max_per_image"])
    print(pd.Series(counts).unstack(0).fillna(0).astype(int))
    print("Done, crops in", cfg["paths"]["crops_dir"])


def main():
    ap = argparse.ArgumentParser(description="AGAR data preparation")
    ap.add_argument("--config", default="configs/data.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stats")
    v = sub.add_parser("vis"); v.add_argument("stems", nargs="+")
    sub.add_parser("split")
    sub.add_parser("yolo")
    sub.add_parser("crops")
    args = ap.parse_args()

    cfg = load_config(args.config)
    {"stats": cmd_stats, "vis": cmd_vis, "split": cmd_split,
     "yolo": cmd_yolo, "crops": cmd_crops}[args.cmd](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
