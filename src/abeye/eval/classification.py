"""Evaluate the classifier.

- Accuracy: overall fraction correct. With class imbalance it is "propped up" by the majority classes, so also look at each class:
  low precision = other species are often predicted as this one; low recall = this species is often predicted as another.
- Confusion matrix: rows are true, columns are predicted; off-diagonal cells are "A predicted as B".
  A row-normalized version is drawn too, so error rates of minority classes are visible.
- Accuracy per background: different imaging conditions, different difficulty.
- Plate vote: the majority prediction over all colonies on a plate is the plate's species.
  Note AGAR has a few multi-species plates; voting is inherently unfair to them, so only single-species plates are counted.
"""
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import datasets

from ..nets import build_classifier, eval_transform


def load_classifier(weights, device):
    ck = torch.load(weights, map_location=device)
    model = build_classifier(ck["arch"], len(ck["classes"]), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck


@torch.no_grad()
def predict_folder(weights, crops_dir, split="test", batch=256, workers=4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_classifier(weights, device)
    classes = ck["classes"]
    ds = datasets.ImageFolder(Path(crops_dir) / split, eval_transform(ck["size"]))
    remap = {i: classes.index(c) for i, c in enumerate(ds.classes)}  # the test set may be missing some classes
    dl = DataLoader(ds, batch_size=batch, num_workers=workers)
    probs, trues = [], []
    for x, y in dl:
        probs.append(torch.softmax(model(x.to(device)), 1).cpu())
        trues += [remap[int(t)] for t in y]
    probs = torch.cat(probs).numpy()
    df = pd.DataFrame({
        "path": [p for p, _ in ds.samples],
        "stem": [Path(p).stem.rsplit("_", 1)[0] for p, _ in ds.samples],  # file name is <plate>_<index>.jpg
        "true": [classes[t] for t in trues],
        "pred": [classes[i] for i in probs.argmax(1)],
        "conf": probs.max(1),
    })
    return df, classes


def plate_vote(df):
    """Plate-vote accuracy, counting only plates whose colonies all have the same true class."""
    rows = []
    for stem, g in df.groupby("stem"):
        if g["true"].nunique() != 1:
            continue
        rows.append(Counter(g["pred"]).most_common(1)[0][0] == g["true"].iloc[0])
    return float(np.mean(rows)) if rows else float("nan"), len(rows)


def plot_confusion(df, classes, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    cm = confusion_matrix(df["true"], df["pred"], labels=classes)
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax[0], xticks_rotation=45, cmap="Blues", colorbar=False)
    ax[0].set_title("Counts")
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    ConfusionMatrixDisplay(cmn, display_labels=classes).plot(ax=ax[1], xticks_rotation=45, cmap="Blues",
                                                             colorbar=False, values_format=".2f")
    ax[1].set_title("Row-normalized (recall per class)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    return cm


def top_confusions(cm, classes, k=5):
    pairs = [(classes[i], classes[j], int(cm[i, j]))
             for i in range(len(classes)) for j in range(len(classes)) if i != j and cm[i, j] > 0]
    return sorted(pairs, key=lambda p: -p[2])[:k]
