"""Entry script for training.

    python scripts/train.py counter       # train the counting model (YOLO), settings in configs/counter.yaml
    python scripts/train.py classifier    # train the classifier (ResNet), settings in configs/classifier.yaml

The two models are independent; train either one first. Start with very few epochs (set epochs to 2 in the yaml)
to check that nothing crashes, then set the real number of epochs back.
"""
import argparse

from abeye.config import load_config


def main():
    ap = argparse.ArgumentParser(description="Train models")
    ap.add_argument("what", choices=["counter", "classifier"])
    ap.add_argument("--config", help="default: configs/<what>.yaml")
    ap.add_argument("--data-config", default="configs/data.yaml", help="used to read the class list")
    args = ap.parse_args()

    cfg = load_config(args.config or f"configs/{args.what}.yaml")
    if args.what == "counter":
        from abeye.train.train_counter import train_counter
        train_counter(cfg)
    else:
        from abeye.train.train_classifier import train_classifier
        classes = load_config(args.data_config)["classes"]
        train_classifier(cfg, classes)


# On Windows, multi-process data loading (workers > 0) needs this guard, otherwise the script keeps re-launching itself
if __name__ == "__main__":
    main()
