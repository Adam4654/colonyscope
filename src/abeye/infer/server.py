"""Inference service (runner): wraps ColonyPipeline in an HTTP API, so other programs can upload a photo and get the result.

Endpoints:
  GET  /health          whether the service is up, which backend it uses, model parameters
  POST /predict         upload one image (form field name: file); returns total count, count per species, and every box
  POST /predict/image   same, but returns a JPEG with the boxes drawn, for human review

Design points (also real deployment issues):
- Models are loaded once at startup. Loading a TensorRT engine takes seconds; it cannot happen on every request.
- The GPU handles one request at a time (a lock). Concurrent inference on a 6 GB GPU runs out of memory; queuing beats crashing.
- Responses include timings and model version info, so when something goes wrong you can trace which model produced the result.
"""
import io
import os
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response

from .pipeline import ColonyPipeline

BACKEND = os.environ.get("ABEYE_BACKEND", "pt")   # pt / onnx / trt, chosen with an environment variable when starting the service
_pipe = None
_lock = threading.Lock()


def get_pipe():
    global _pipe
    if _pipe is None:
        _pipe = ColonyPipeline(BACKEND)
    return _pipe


@asynccontextmanager
async def lifespan(app):
    """Load the models when the service starts, so the first request does not have to wait."""
    t = time.perf_counter()
    get_pipe()
    print(f"Models loaded (backend {BACKEND}, took {time.perf_counter() - t:.1f} s)")
    yield


app = FastAPI(title="ABEye colony counter", lifespan=lifespan)


def _run(upload: UploadFile):
    if not (upload.content_type or "").startswith("image/"):
        raise HTTPException(400, "Please upload an image file")
    data = upload.file.read()
    # ColonyPipeline reads a file path, so write to a temporary file first
    suffix = Path(upload.filename or "x.jpg").suffix or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(data)
        tmp = f.name
    try:
        with _lock:
            return get_pipe()(tmp), tmp
    except Exception:
        os.unlink(tmp)
        raise


@app.get("/health")
def health():
    p = get_pipe()
    return {"status": "ok", "backend": BACKEND, "classes": p.classes, "conf": p.conf,
            "imgsz": p.det_cfg["imgsz"], "source": p.meta.get("source", {})}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    r, tmp = _run(file)
    os.unlink(tmp)
    classes = get_pipe().classes
    return {
        "filename": file.filename,
        "count": r["count"],
        "per_class": r["per_class"],
        "colonies": [
            {"box": [round(float(v), 1) for v in b], "score": round(float(s), 3),
             "class": classes[int(k)], "class_prob": round(float(pr.max()), 3)}
            for b, s, k, pr in zip(r["boxes"], r["scores"], r["labels"], r["probs"])
        ],
        "time_ms": {k: round(v, 1) for k, v in r["time_ms"].items()},
        "backend": BACKEND,
    }


@app.post("/predict/image")
def predict_image(file: UploadFile = File(...)):
    r, tmp = _run(file)
    img = get_pipe().draw(r)
    os.unlink(tmp)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return Response(buf.getvalue(), media_type="image/jpeg",
                    headers={"X-Colony-Count": str(r["count"])})
