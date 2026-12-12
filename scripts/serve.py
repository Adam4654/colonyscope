"""Start the inference service (runner).

    python scripts/serve.py --backend trt --port 8000

Once started:
  - open http://127.0.0.1:8000/docs in a browser to upload an image and test it on the page (FastAPI's built-in API docs)
  - test from the command line:  curl.exe -F "file=@data/AGAR/dataset/13000.jpg" http://127.0.0.1:8000/predict
  - or run:    python scripts/serve.py --selftest data/AGAR/dataset/13000.jpg
--host 0.0.0.0 lets other machines on the LAN connect (mind the firewall and security); by default only this machine can connect.
"""
import argparse
import os
import sys


def selftest(url, image):
    """Send one request from Python, without a browser, to check that the service works."""
    import json
    import urllib.request
    import uuid

    boundary = uuid.uuid4().hex
    with open(image, "rb") as f:
        data = f.read()
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{os.path.basename(image)}\"\r\n"
            f"Content-Type: image/jpeg\r\n\r\n").encode() + data + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(url + "/predict", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    r = json.loads(urllib.request.urlopen(req).read())
    print(f"{r['count']} colonies {r['per_class']}, time {r['time_ms']}, backend {r['backend']}")
    print("First colony:", r["colonies"][0] if r["colonies"] else "none")


def main():
    ap = argparse.ArgumentParser(description="ABEye inference service")
    ap.add_argument("--backend", default="pt", choices=["pt", "onnx", "trt"])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--selftest", metavar="IMAGE", help="do not start the service; send one image to an already running service as a test")
    args = ap.parse_args()

    if args.selftest:
        selftest(f"http://{args.host}:{args.port}", args.selftest)
        return
    os.environ["ABEYE_BACKEND"] = args.backend  # read by server.py at import time
    import uvicorn
    uvicorn.run("abeye.infer.server:app", host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    sys.exit(main())
