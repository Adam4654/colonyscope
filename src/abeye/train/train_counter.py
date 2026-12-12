"""Train the counting model: YOLO detects every colony, and counting the boxes gives the count.

Why count by detection instead of regressing a number directly?
- every count can be drawn on the image and checked, so errors are obvious;
- AGAR already has a box for every colony, and detection makes full use of these annotations;
- the detected boxes can also be passed to the classifier to identify the species.

YOLO training details (data loading, augmentation, loss, learning rate, etc.) are all handled by the Ultralytics library;
we only tell it where the data is, which model to use, and how many epochs to train.
"""
from pathlib import Path

from ..config import PROJECT_ROOT


def train_counter(cfg):
    from ultralytics import YOLO

    data_yaml = PROJECT_ROOT / cfg["data_yaml"]
    if not data_yaml.exists():
        raise FileNotFoundError(f"{data_yaml} does not exist, run python scripts/prepare_data.py yolo first")

    # On the first run, COCO-pretrained weights are downloaded automatically: fine-tune on top of "general object detection" (transfer learning)
    m = PROJECT_ROOT / cfg["model"]
    model = YOLO(str(m) if m.exists() else cfg["model"])  # a local weights file, or an official model name (downloaded automatically)
    model.train(
        data=str(data_yaml),
        epochs=cfg["epochs"],
        imgsz=cfg["imgsz"],
        batch=cfg["batch"],
        workers=cfg["workers"],
        patience=cfg["patience"],
        max_det=cfg["max_det"],
        device=cfg["device"],
        project=str(PROJECT_ROOT / cfg["project"]),
        name=cfg["name"],
        plots=True,
        **cfg.get("augment", {}),
    )
    # model.trainer.save_dir is this run's output folder (on a name clash YOLO appends 2, 3 ...)
    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    print(f"\nTraining finished: {save_dir}")
    print(f"  Best weights: {best}")
    print(f"  Training curves: {save_dir / 'results.png'}")
    return best
