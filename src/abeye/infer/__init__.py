"""Inference module: PyTorch / ONNX Runtime / TensorRT backends share one pipeline."""
from .pipeline import ColonyPipeline

__all__ = ["ColonyPipeline"]
