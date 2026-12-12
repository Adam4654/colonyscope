"""Export entry: collect the chosen models into models/ and export ONNX and TensorRT.

    # 1) Export ONNX (works on any machine)
    python scripts/export.py onnx --counter runs/counter/yolo11n_quick/weights/best.pt --classifier runs/classifier/resnet18_quick/best.pt
    # 2) Build TensorRT (needs pip install tensorrt-cu12, and must run on the deployment GPU)
    python scripts/export.py trt

models/ will finally contain:
    counter.pt  counter.onnx  counter.engine
    classifier.pt  classifier.onnx  classifier.engine
    meta.json   every parameter inference needs: input size, count threshold, class order, crop settings
The inference module only reads models/ and no longer cares which training run in runs/ produced them.
"""
import argparse
import json
import shutil
from pathlib import Path

from abeye.config import PROJECT_ROOT, load_config

MODELS = PROJECT_ROOT / "models"


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def cmd_onnx(args):
    from abeye.export.to_onnx import check_classifier_onnx, export_classifier_onnx, export_counter_onnx

    MODELS.mkdir(exist_ok=True)
    data_cfg = load_config(args.data_config)
    thr_file = PROJECT_ROOT / "runs/eval/counter/threshold.txt"
    conf = float(thr_file.read_text()) if thr_file.exists() else 0.25
    if not thr_file.exists():
        print("[note] runs/eval/counter/threshold.txt not found, using count threshold 0.25 for now; export again after running evaluate.py counter")

    # Counting model: copy to models/counter.pt first, then export; the ONNX file is written next to it
    shutil.copy(_abs(args.counter), MODELS / "counter.pt")
    onnx_c = export_counter_onnx(MODELS / "counter.pt", args.imgsz)
    print("Counter ONNX:", onnx_c)

    shutil.copy(_abs(args.classifier), MODELS / "classifier.pt")
    onnx_k, ck, model = export_classifier_onnx(MODELS / "classifier.pt", MODELS / "classifier.onnx")
    print("Classifier ONNX:", onnx_k)
    try:
        err = check_classifier_onnx(model, onnx_k, ck["size"])
        print(f"  Max output difference ONNX vs PyTorch: {err:.2e} (< 1e-3 counts as matching)")
    except ImportError:
        print("  (install onnxruntime-gpu to verify automatically)")

    meta = {
        "counter": {"imgsz": args.imgsz, "conf": conf, "max_det": 1000,
                    "max_side": data_cfg["yolo"]["max_side"]},
        "classifier": {"classes": ck["classes"], "size": ck["size"], "pad": data_cfg["crops"]["pad"],
                       "arch": ck["arch"]},
        "source": {"counter": str(args.counter), "classifier": str(args.classifier)},
    }
    (MODELS / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Parameters written to", MODELS / "meta.json")


def cmd_trt(args):
    from abeye.export.build_trt import build_classifier_engine, build_counter_engine

    meta = json.loads((MODELS / "meta.json").read_text(encoding="utf-8"))
    half = not args.fp32
    e1 = build_counter_engine(MODELS / "counter.pt", meta["counter"]["imgsz"], half=half)
    print("Counter engine:", e1)
    e2 = build_classifier_engine(MODELS / "classifier.onnx", MODELS / "classifier.engine",
                                 meta["classifier"]["size"], half=half)
    print("Classifier engine:", e2)
    meta["trt"] = {"fp16": half}
    (MODELS / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Export models")
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("onnx")
    o.add_argument("--counter", required=True, help="YOLO best.pt")
    o.add_argument("--classifier", required=True, help="classifier best.pt")
    o.add_argument("--imgsz", type=int, default=1280, help="same as in training")
    o.add_argument("--data-config", default="configs/data.yaml")
    t = sub.add_parser("trt")
    t.add_argument("--fp32", action="store_true", help="do not use FP16 (slower, but closer to PyTorch results)")
    args = ap.parse_args()
    cmd_onnx(args) if args.cmd == "onnx" else cmd_trt(args)


if __name__ == "__main__":
    main()
