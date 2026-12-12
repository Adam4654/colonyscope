"""Three inference backends for the classifier: PyTorch / ONNX Runtime / TensorRT.

All three take exactly the same input (the same numpy array, produced by preprocess.py) and all output logits.
So when comparing them, any difference can only come from the inference engine itself, not from different preprocessing.
"""
import numpy as np


class TorchClassifier:
    def __init__(self, path):
        import torch
        from ..nets import build_classifier
        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(path, map_location=self.device)
        self.model = build_classifier(ck["arch"], len(ck["classes"]), pretrained=False)
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(self.device).eval()

    def __call__(self, x):
        with self.torch.no_grad():
            return self.model(self.torch.from_numpy(x).to(self.device)).float().cpu().numpy()


class OnnxClassifier:
    def __init__(self, path):
        import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()  # let onnxruntime-gpu use the CUDA/cuDNN libraries bundled with PyTorch
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                     if p in ort.get_available_providers()]
        self.sess = ort.InferenceSession(str(path), providers=providers)
        print("  ONNX Runtime using:", self.sess.get_providers()[0])

    def __call__(self, x):
        return self.sess.run(None, {"images": x})[0]


class TrtClassifier:
    """Uses the TensorRT Python API directly. GPU buffers are managed with PyTorch CUDA tensors, avoiding extra dependencies."""

    def __init__(self, path):
        import tensorrt as trt
        import torch
        self.torch = torch
        logger = trt.Logger(trt.Logger.WARNING)
        with open(path, "rb") as f, trt.Runtime(logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        # Max batch set at build time (max_batch in build_trt.py); larger inputs are split into chunks
        self.max_batch = self.engine.get_tensor_profile_shape("images", 0)[2][0]
        self.n_classes = self.engine.get_tensor_shape("logits")[1]

    def __call__(self, x):
        torch = self.torch
        outs = []
        stream = torch.cuda.current_stream()
        for i in range(0, len(x), self.max_batch):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + self.max_batch])).cuda()
            out = torch.empty((len(xb), self.n_classes), dtype=torch.float32, device="cuda")
            self.ctx.set_input_shape("images", tuple(xb.shape))
            self.ctx.set_tensor_address("images", xb.data_ptr())
            self.ctx.set_tensor_address("logits", out.data_ptr())
            self.ctx.execute_async_v3(stream.cuda_stream)
            stream.synchronize()
            outs.append(out.cpu().numpy())
        return np.concatenate(outs) if outs else np.zeros((0, self.n_classes), np.float32)


def load_classifier(backend, models_dir):
    cls, name = {"pt": (TorchClassifier, "classifier.pt"),
                 "onnx": (OnnxClassifier, "classifier.onnx"),
                 "trt": (TrtClassifier, "classifier.engine")}[backend]
    return cls(models_dir / name)
