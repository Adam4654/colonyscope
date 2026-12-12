"""Export trained PyTorch models to ONNX.

ONNX is a portable model format: train in PyTorch, then hand the model to faster inference engines like ONNX Runtime or TensorRT for deployment.
Always verify after export: for the same input, ONNX and PyTorch outputs must match, otherwise the deployed results cannot be trusted.
"""
from pathlib import Path

import numpy as np
import torch

from ..nets import build_classifier


def export_counter_onnx(weights, imgsz, opset=17):
    """YOLO uses Ultralytics' built-in export. The input size is fixed at imgsz x imgsz (TensorRT optimizes fixed shapes best)."""
    from ultralytics import YOLO
    path = YOLO(str(weights)).export(format="onnx", imgsz=imgsz, opset=opset, simplify=True, dynamic=False)
    return Path(path)


def export_classifier_onnx(weights, out_path, opset=17):
    """The classifier uses torch.onnx.export. The batch dimension is dynamic: however many colonies are detected on a plate are fed in at once."""
    ck = torch.load(weights, map_location="cpu")
    model = build_classifier(ck["arch"], len(ck["classes"]), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    size = ck["size"]
    dummy = torch.randn(1, 3, size, size)
    torch.onnx.export(
        model, dummy, str(out_path),
        input_names=["images"], output_names=["logits"],
        dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=opset, dynamo=False,  # use the classic exporter, the most stable for networks like ResNet
    )
    return Path(out_path), ck, model


def check_classifier_onnx(model, onnx_path, size, n=8):
    """Compare PyTorch and ONNX Runtime outputs on random input; returns the max absolute difference."""
    import onnxruntime as ort
    x = torch.randn(n, 3, size, size)
    with torch.no_grad():
        ref = model(x).numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"images": x.numpy()})[0]
    return float(np.abs(ref - got).max())
