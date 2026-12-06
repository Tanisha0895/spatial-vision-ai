"""
benchmark_transport.py - End-Sem goal B: HTTP POST vs WebSocket, same frames, same server.

For each frame: round-trip time measured by the client, minus the server's own processing time
(server_ms) = transport overhead (encoding, connection, headers, network). Run with the server up:

  python server.py --backend onnx            (terminal 1)
  python eval/benchmark_transport.py         (terminal 2)
  python eval/benchmark_transport.py --server http://192.168.1.5:8000   (measure over Wi-Fi)
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from client import Transport  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--voc", type=Path, default=ROOT / "data/voc_test/VOCdevkit/VOC2007")
    a = ap.parse_args()

    files = sorted((a.voc / "JPEGImages").glob("*.jpg")) if (a.voc / "JPEGImages").exists() else \
        [ROOT / "test.jpg", ROOT / "test2.jpg"]
    files = [random.Random(5).choice(files) for _ in range(a.n)]
    jpgs = [cv2.imencode(".jpg", cv2.resize(cv2.imread(str(f)), (640, 480)),
                         [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes() for f in files]

    out = {"server": a.server, "frames": a.n, "jpeg_kb_mean": round(np.mean([len(j) for j in jpgs]) / 1024, 1)}
    for name, ws in (("HTTP POST", False), ("WebSocket", True)):
        net = Transport(a.server, ws, timeout=10)
        for j in jpgs[:3]:
            net.send(j)  # warm-up (connection setup, model caches)
        rtt, srv = [], []
        for j in jpgs:
            t0 = time.perf_counter()
            r = net.send(j)
            rtt.append(1000 * (time.perf_counter() - t0))
            srv.append(r["server_ms"])
        net.close()
        over = np.array(rtt) - np.array(srv)
        out[name] = {"round_trip_ms_median": round(float(np.median(rtt)), 1),
                     "server_ms_median": round(float(np.median(srv)), 1),
                     "transport_overhead_ms_median": round(float(np.median(over)), 2),
                     "transport_overhead_ms_p90": round(float(np.percentile(over, 90)), 2)}
        print(f"{name:<10} round trip {np.median(rtt):6.1f} ms | server {np.median(srv):6.1f} ms | "
              f"overhead median {np.median(over):5.2f} ms, p90 {np.percentile(over, 90):5.2f} ms", flush=True)
    p = ROOT / "eval" / "results_transport.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"Saved {p}")
