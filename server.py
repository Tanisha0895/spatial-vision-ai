"""
server.py - Spatial AI backend (FastAPI). All AI processing happens here.

The client (camera device) sends a frame -> YOLOv8 + MiDaS + face direction run here ->
detections and the alert sentence are returned. Also serves the live browser dashboard.

Run on this laptop:     python server.py
From another device:    python server.py   then on the camera device:
                        python client.py --server http://<this-laptop-IP>:8000
Options:                python server.py --port 8000 --model yolov8s.pt --no-face-dir --gender-model none
                        python server.py --backend onnx   (ONNX Runtime; run export_onnx.py once)
Also works as:          uvicorn server:app --host 0.0.0.0 --port 8000
                        (settings via env vars SVAI_MODEL=yolov8s.pt, SVAI_FACE_DIR=0, SVAI_GENDER=none)

Phone app (End-Sem goal A):  python server.py --https   then open the printed https://<IP>:8443/app
                        on the phone (same Wi-Fi). HTTPS is needed because phone browsers only
                        allow the camera and microphone on secure pages.

Endpoints:
  POST /process_frame                    JPEG frame -> {"detections", "alert", "server_ms"}
  WS   /ws                               WebSocket: send JPEG bytes, receive the same JSON (End-Sem goal B)
  GET  /app                              phone web app (camera + voice commands + spoken alerts)
  GET  /health                           client checks that the server is up
  GET  /                                 live dashboard (browser)
  GET  /stream/{combined|camera|depth}   MJPEG video
  GET  /api/telemetry                    data for the dashboard
"""
import argparse
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, StreamingResponse

from alerts import build_alert
from drawing import draw, heatmap
from spatial_core import SpatialAI

HERE = Path(__file__).parent
ai = None                      # loaded once at startup
model_lock = threading.Lock()  # one frame through the models at a time
state_lock = threading.Lock()
state = {"camera": None, "depth": None, "combined": None, "detections": [], "alert": None,
         "updated": 0.0, "fps": 0.0, "resolution": "-", "server_ms": 0.0}


def load_models(model=None, face_dir=None, gender_model=None, backend=None, depth=None):
    global ai
    if ai is None:
        model = model or os.environ.get("SVAI_MODEL", "yolov8n.pt")
        face_dir = face_dir if face_dir is not None else os.environ.get("SVAI_FACE_DIR", "1") != "0"
        gender_model = gender_model or os.environ.get("SVAI_GENDER", "insightface")
        backend = backend or os.environ.get("SVAI_BACKEND", "torch")
        depth = depth or os.environ.get("SVAI_DEPTH", "metric")
        ai = SpatialAI(model=model, face_dir=face_dir,
                       gender_model=None if gender_model == "none" else gender_model, backend=backend,
                       depth_model=depth)
        # warm-up: the very first frame is slow (models finish loading), so do it now, not on the phone
        try:
            t0 = time.time()
            ai.analyze(np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8))
            print(f"[init] warm-up done ({time.time() - t0:.1f} s)", flush=True)
        except Exception as e:
            print(f"[init] warm-up skipped: {e}", flush=True)


@asynccontextmanager
async def lifespan(_app):
    load_models()  # no-op if `python server.py` already loaded them
    yield


app = FastAPI(title="Spatial AI Backend", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "device": ai.device if ai else None}


class _DashboardWorker:
    """Single background thread; keeps only the newest frame (older ones are skipped, never queued)."""

    def __init__(self):
        self.job, self.cv = None, threading.Condition()
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, *job):
        with self.cv:
            self.job = job
            self.cv.notify()

    def _run(self):
        while True:
            with self.cv:
                while self.job is None:
                    self.cv.wait()
                (frame, depth, detections, alert, server_ms), self.job = self.job, None
            cam = draw(frame.copy(), detections)
            dep = draw(heatmap(depth), detections)
            enc = lambda img: cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
            if dep.shape[:2] != cam.shape[:2]:
                dep = cv2.resize(dep, (cam.shape[1], cam.shape[0]))
            with state_lock:
                now = time.time()
                dt = now - state["updated"]
                state.update(camera=enc(cam), depth=enc(dep), combined=enc(np.hstack((cam, dep))),
                             detections=detections, alert=alert, server_ms=server_ms,
                             fps=round(0.8 * state["fps"] + 0.2 / dt, 1) if 0 < dt < 5 else 0.0,
                             resolution=f"{frame.shape[1]}x{frame.shape[0]}", updated=now)


_dash = _DashboardWorker()


def analyze_jpeg(data, pitch=None):
    """Shared by HTTP POST and WebSocket: JPEG bytes -> result dict (or None if not an image)."""
    t0 = time.perf_counter()
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return None

    with model_lock:
        detections, depth = ai.analyze(frame, pitch=pitch)
    alert = build_alert(detections)
    server_ms = round((time.perf_counter() - t0) * 1000, 1)

    # Dashboard images are drawn + JPEG-encoded in a background thread AFTER the answer goes back,
    # so the user's alert is never delayed by the dashboard (saves ~8 ms per frame).
    _dash.submit(frame, depth, detections, alert, server_ms)
    return {"detections": detections, "alert": alert, "server_ms": server_ms,
            "width": frame.shape[1], "height": frame.shape[0]}


# NOTE: plain `def`, deliberately not `async def`. Inference is CPU-heavy; inside `async def` it
# would block the whole server (that is why the old server.2.py dashboard froze). A plain `def`
# runs in FastAPI's thread pool, so the dashboard and video streams stay smooth.
@app.post("/process_frame")
def process_frame(file: UploadFile = File(...)):
    result = analyze_jpeg(file.file.read())
    if result is None:
        raise HTTPException(400, "Invalid image")
    return result


@app.websocket("/ws")
async def ws(websocket: WebSocket):
    """One persistent connection per client. Client sends a JPEG, waits for the answer, sends the next
    (stop-and-wait), so frames never pile up when the server is slower than the camera."""
    await websocket.accept()
    pitch = None   # phone tilt from its gravity sensor (sent as a small text message before frames)
    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("text"):
                try:
                    p = json.loads(msg["text"]).get("pitch")
                    pitch = float(p) if p is not None else None
                except (ValueError, TypeError, AttributeError):
                    pass
                continue
            data = msg.get("bytes")
            if not data:
                continue
            result = await run_in_threadpool(analyze_jpeg, data, pitch)  # keep the event loop free
            await websocket.send_json(result if result is not None else {"error": "invalid image"})
    except (WebSocketDisconnect, RuntimeError):
        pass   # the phone closed the page or reconnected while a frame was being processed


@app.get("/app", response_class=HTMLResponse)
def phone_app():
    return (HERE / "phone_app.html").read_text(encoding="utf-8")


@app.get("/phone", response_class=HTMLResponse)
def phone_link_page():
    """Big QR code of the public phone link (written by tunnel.py) - show this on the projector."""
    import base64
    import html
    import io
    f = HERE / "phone_link.txt"
    if not f.exists():
        return ("<body style='font-family:sans-serif;background:#000;color:#fff;padding:40px'>"
                "<h1>No public link yet</h1><p>Start with <b>python run.py --phone</b>.</p>"
                "<script>setTimeout(()=>location.reload(),3000)</script></body>")
    url = f.read_text().strip()
    img = ""
    try:
        import qrcode
        buf = io.BytesIO()
        qrcode.make(url, border=2, box_size=12).save(buf, format="PNG")
        img = f"<img alt='QR code' src='data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}'>"
    except Exception:
        pass
    u = html.escape(url)
    return (f"<!doctype html><meta name=viewport content='width=device-width,initial-scale=1'>"
            f"<title>Spatial Vision - phone link</title>"
            f"<body style='margin:0;min-height:100vh;display:flex;flex-direction:column;align-items:center;"
            f"justify-content:center;gap:20px;background:#000;color:#fff;font-family:system-ui,sans-serif'>"
            f"<h1 style='margin:0'>Scan to try Spatial Vision AI</h1>{img}"
            f"<p style='font-size:22px'><a style='color:#ffd400' href='{u}'>{u}</a></p>"
            f"<p style='color:#aaa'>Any phone, any network. Allow camera and microphone, then press START.</p></body>")


def mjpeg(kind):
    while True:
        with state_lock:
            data = state[kind]
        if data is None:
            time.sleep(0.05)
            continue
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"
        time.sleep(0.05)


@app.get("/stream/{kind}")
def stream(kind: str):
    if kind not in ("combined", "camera", "depth"):
        raise HTTPException(404)
    return StreamingResponse(mjpeg(kind), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/telemetry")
def telemetry():
    with state_lock:
        dets = state["detections"]
        close = [d for d in dets if d["status"] == "VERY CLOSE"]
        closest = max(close, key=lambda d: d["depth_val"]) if close else None
        return {
            "active": time.time() - state["updated"] < 3.0,
            "fps": state["fps"], "server_ms": state["server_ms"], "resolution": state["resolution"],
            "device": (ai.device if ai else "-").upper(),
            "danger_count": len(close),
            "closest_object": closest["label"] if closest else None,
            "closest_depth": closest["depth_val"] if closest else 0.0,
            "alert": state["alert"], "detections": dets, "last_updated": state["updated"],
        }


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return (HERE / "dashboard.html").read_text(encoding="utf-8")


def make_cert(ip):
    """Self-signed HTTPS certificate for this laptop's LAN IP (created once, saved in certs/)."""
    import datetime
    import ipaddress
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID
    d = HERE / "certs"
    cert, key = d / f"cert_{ip}.pem", d / f"key_{ip}.pem"
    if cert.exists() and key.exists():
        return cert, key
    d.mkdir(exist_ok=True)
    k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Spatial Vision AI (local)")])
    now = datetime.datetime.now(datetime.timezone.utc)
    san = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
    if ip != "127.0.0.1":
        san.append(x509.IPAddress(ipaddress.ip_address(ip)))
    c = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(k.public_key())
         .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
         .not_valid_after(now + datetime.timedelta(days=365))
         .add_extension(x509.SubjectAlternativeName(san), critical=False).sign(k, hashes.SHA256()))
    key.write_bytes(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                    serialization.NoEncryption()))
    cert.write_bytes(c.public_bytes(serialization.Encoding.PEM))
    return cert, key


def lan_ip():
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


if __name__ == "__main__":
    import uvicorn
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="0.0.0.0", help="0.0.0.0 = other devices on the network can connect")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--no-face-dir", action="store_true")
    p.add_argument("--gender-model", default="insightface", choices=["insightface", "googlenet", "none"])
    p.add_argument("--backend", default="torch", choices=["torch", "onnx"])
    p.add_argument("--depth", default="metric", choices=["metric", "midas"],
                   help="metric = Depth Anything V2 (metres, sees walls/doors); midas = original relative depth")
    p.add_argument("--https", action="store_true",
                   help="serve HTTPS (needed for the phone app's camera/mic); default port 8443")
    a = p.parse_args()
    load_models(a.model, not a.no_face_dir, a.gender_model, a.backend, a.depth)
    ip = lan_ip()
    ssl = {}
    if a.https:
        port = a.port if a.port != 8000 else 8443
        cert, key = make_cert(ip)
        ssl = {"ssl_certfile": str(cert), "ssl_keyfile": str(key)}
        print("\n" + "=" * 70)
        print(f" PHONE APP (same Wi-Fi)       : https://{ip}:{port}/app")
        print(f" Dashboard (this laptop)      : https://127.0.0.1:{port}")
        print(" First visit shows a security warning (self-signed certificate):")
        print("   Android Chrome -> Advanced -> Proceed   |   iPhone Safari -> Show Details -> visit website")
        print("=" * 70 + "\n", flush=True)
    else:
        port = a.port
        print("\n" + "=" * 64)
        print(f" Dashboard (this laptop)      : http://127.0.0.1:{port}")
        print(f" Client on another device     : python client.py --server http://{ip}:{port}")
        print(f" Flutter app: server address  : {ip}:{port}")
        print(f" Browser phone app needs HTTPS: python server.py --https")
        print("=" * 64 + "\n", flush=True)
    uvicorn.run(app, host=a.host, port=port, log_level="warning", **ssl)
