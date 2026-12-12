"""Build ONNX models into TensorRT engines (.engine).

TensorRT optimizes for "this exact GPU + this exact TensorRT version" (kernel selection, layer fusion, FP16, etc.),
so an .engine file cannot be used across GPU models or TensorRT versions; it must be rebuilt on the deployment machine.
This is an often overlooked deployment difficulty: .onnx is portable, .engine is not.

FP16 (half precision) is usually almost twice as fast, but the numbers differ slightly:
- classification: probabilities shift a little; a few colonies near a decision boundary may change class;
- counting: box confidences shift a little; boxes right at the threshold may add or lose one.
So after export, compare the counts and classes of every backend with the script in tests/.
"""
from pathlib import Path


def build_counter_engine(weights, imgsz, half=True, workspace_gb=2):
    """For YOLO, Ultralytics exports the engine directly (internally it exports ONNX first and then calls TensorRT)."""
    from ultralytics import YOLO
    path = YOLO(str(weights)).export(format="engine", imgsz=imgsz, half=half, device=0,
                                     workspace=workspace_gb, simplify=True)
    return Path(path)


def build_classifier_engine(onnx_path, engine_path, size, half=True, max_batch=256, opt_batch=64,
                            workspace_gb=2):
    """Build the classifier with the TensorRT Python API.

    The batch size is dynamic in the ONNX, so TensorRT needs the batch range (optimization profile):
    minimum 1, most common opt_batch, maximum max_batch. Inputs larger than the maximum must be sent in chunks.
    """
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError("ONNX parsing failed:\n" + "\n".join(errors))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
    if half and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    profile = builder.create_optimization_profile()
    profile.set_shape("images", (1, 3, size, size), (opt_batch, 3, size, size), (max_batch, 3, size, size))
    config.add_optimization_profile(profile)

    print("TensorRT is building the classifier (the first time can take a few minutes) ...")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT build failed, see the log above")
    Path(engine_path).write_bytes(serialized)
    return Path(engine_path)
