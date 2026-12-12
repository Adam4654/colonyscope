"""Train the classifier: input a colony crop, output its species.

Use an ImageNet-pretrained ResNet, replace only the last layer with 5 classes, then fine-tune the whole network (transfer learning):
edge, texture and color features learned on ImageNet are just as useful for colonies, so it trains well and fast even with limited data.

Each epoch does two things:
1. learn on the training set (forward -> loss -> backpropagation -> update parameters);
2. only evaluate on the validation set, without learning, to see how the model does on "unseen data".
Only the epoch with the best validation accuracy is saved, so an overfitted model is not kept.
"""
import json
import time
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets

from ..config import PROJECT_ROOT
from ..nets import build_classifier, eval_transform, train_transform


def _next_run_dir(project, name):
    """If runs/classifier/resnet18_lowres already exists, use resnet18_lowres2, 3 ... instead of overwriting old results."""
    d, i = project / name, 2
    while d.exists():
        d, i = project / f"{name}{i}", i + 1
    d.mkdir(parents=True)
    return d


def _run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)  # training mode enables BatchNorm updates etc.; eval mode turns them off
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=scaler is not None):
                logits = model(x)
                loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                if scaler is not None:          # mixed precision: scale the loss up to prevent gradient underflow
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)
    return loss_sum / total, correct / total


def train_classifier(cfg, classes):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

    crops = PROJECT_ROOT / cfg["crops_dir"]
    train_ds = datasets.ImageFolder(crops / "train", train_transform(cfg["size"]))
    val_ds = datasets.ImageFolder(crops / "val", eval_transform(cfg["size"]))
    # ImageFolder numbers classes by folder name in alphabetical order; this must match the classes order in data.yaml
    if train_ds.classes != list(classes) or val_ds.classes != list(classes):
        raise ValueError(f"Class mismatch: train {train_ds.classes} / val {val_ds.classes} / config {classes}")

    # Class imbalance (many E.coli, few B.subtilis): give minority classes a larger loss weight
    counts = Counter(train_ds.targets)
    weights = torch.tensor([len(train_ds) / (len(classes) * counts[i]) for i in range(len(classes))])
    print("Training samples per class:", {c: counts[i] for i, c in enumerate(classes)})
    print("Loss weights:", {c: round(w.item(), 2) for c, w in zip(classes, weights)})

    kw = dict(batch_size=cfg["batch"], num_workers=cfg["workers"], pin_memory=device.type == "cuda",
              persistent_workers=cfg["workers"] > 0)
    train_dl = DataLoader(train_ds, shuffle=True, **kw)
    val_dl = DataLoader(val_ds, shuffle=False, **kw)

    model = build_classifier(cfg["arch"], len(classes), cfg["pretrained"]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    # Cosine annealing: the learning rate decays smoothly from lr to near 0, small fine-tuning steps at the end
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler() if cfg["amp"] and device.type == "cuda" else None

    run_dir = _next_run_dir(PROJECT_ROOT / cfg["project"], cfg["name"])
    history, best_acc = [], 0.0
    for epoch in range(1, cfg["epochs"] + 1):
        t = time.time()
        tr_loss, tr_acc = _run_epoch(model, train_dl, criterion, device, optimizer, scaler)
        va_loss, va_acc = _run_epoch(model, val_dl, criterion, device)
        scheduler.step()
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, val_loss=va_loss, val_acc=va_acc))
        mark = ""
        if va_acc > best_acc:
            best_acc = va_acc
            # Besides the weights, also save classes, architecture and input size: evaluation/export/inference then need only this one file
            torch.save({"state_dict": model.state_dict(), "classes": list(classes),
                        "arch": cfg["arch"], "size": cfg["size"], "epoch": epoch, "val_acc": va_acc},
                       run_dir / "best.pt")
            mark = "  <- saved"
        print(f"epoch {epoch:3d}/{cfg['epochs']} | train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
              f"val loss {va_loss:.3f} acc {va_acc:.3f} | {time.time() - t:.0f}s{mark}")

    _save_history(history, run_dir)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nTraining finished: {run_dir}")
    print(f"  Best val accuracy {best_acc:.4f}, weights {run_dir / 'best.pt'}")
    print(f"  Training curves {run_dir / 'curves.png'} (train keeps rising while val stalls or drops = overfitting)")
    return run_dir / "best.pt"


def _save_history(history, run_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    h = pd.DataFrame(history)
    h.to_csv(run_dir / "history.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    h.plot(x="epoch", y=["train_loss", "val_loss"], ax=ax[0], title="loss", marker="o")
    h.plot(x="epoch", y=["train_acc", "val_acc"], ax=ax[1], title="accuracy", marker="o")
    fig.tight_layout()
    fig.savefig(run_dir / "curves.png", dpi=120)
