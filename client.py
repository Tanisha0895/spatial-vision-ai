"""
client.py - The camera + voice side (edge device). The AI models do NOT run here,
so this works on a light laptop / Raspberry Pi while the server runs elsewhere (cloud / another PC).

Webcam frame -> JPEG -> HTTP POST to the server -> detections + alert sentence back
-> boxes and 3x3 grid on screen -> spoken alert if something is very close (with throttling).
If the server connection drops -> red banner on screen + spoken "Connection lost".

Run:    python client.py                                    (server on this laptop)
        python client.py --server http://192.168.1.5:8000   (server on another laptop / cloud)
        python client.py --tts offline                      (voice without internet)
        python client.py --camera 1                         (second webcam, or a video file path)
        python client.py --ws                               (WebSocket instead of HTTP POST, End-Sem goal B)
Keys:   'q' quit, 's' save a screenshot to screenshots/
"""
import argparse
import time
from pathlib import Path

import json

import cv2
import requests

from alerts import AlertManager, Speaker
from drawing import draw


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--server", default="http://127.0.0.1:8000")
    p.add_argument("--camera", default="0", help="webcam number, or a video file path")
    p.add_argument("--tts", default="auto", choices=["auto", "gtts", "offline", "none"],
                   help="auto = gTTS (internet), falls back to offline voice")
    p.add_argument("--timeout", type=float, default=3.0)
    p.add_argument("--ws", action="store_true", help="use one WebSocket connection instead of HTTP POST")
    p.add_argument("--no-window", action="store_true", help="(testing) do not open a window")
    p.add_argument("--max-frames", type=int, default=0, help="(testing) stop after N frames")
    return p.parse_args(argv)


class Transport:
    """Sends a JPEG, returns the server's JSON. HTTP POST (one request per frame) or
    WebSocket (one connection kept open: no per-frame connection/header overhead)."""

    def __init__(self, server, use_ws, timeout):
        self.timeout, self.use_ws, self.conn = timeout, use_ws, None
        base = server.rstrip("/")
        self.url = (base.replace("http", "ws", 1) + "/ws") if use_ws else base + "/process_frame"

    def send(self, jpg):
        if not self.use_ws:
            r = requests.post(self.url, files={"file": ("frame.jpg", jpg, "image/jpeg")}, timeout=self.timeout)
            r.raise_for_status()
            return r.json()
        from websockets.sync.client import connect
        try:
            if self.conn is None:
                self.conn = connect(self.url, open_timeout=self.timeout, max_size=2 ** 22)
            self.conn.send(jpg)
            return json.loads(self.conn.recv(timeout=self.timeout))
        except Exception as e:
            self.close()  # reconnect on the next frame
            raise ConnectionError(str(e)) from e

    def close(self):
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None


def main(args):
    net = Transport(args.server, args.ws, args.timeout)
    url = net.url
    source = int(args.camera) if str(args.camera).isdigit() else args.camera
    alerts = AlertManager(Speaker(args.tts))
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera/video '{args.camera}'. Try --camera 1.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("=" * 64)
    print(f" Server : {url}")
    print(f" Voice  : {args.tts}    |   press 'q' in the window to quit")
    print("=" * 64, flush=True)

    fails, n, fps, prev = 0, 0, 0.0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            print("[camera] no frame (camera unplugged or video ended)")
            break
        h, w = frame.shape[:2]
        if w > 640:
            frame = cv2.resize(frame, (640, int(h * 640 / w)))
            h, w = frame.shape[:2]
        jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

        try:
            data = net.send(jpg)
            fails = 0
            alerts.connection(True)
            draw(frame, data["detections"])
            if data["alert"]:
                cv2.rectangle(frame, (0, h - 34), (w, h), (0, 0, 200), -1)
                cv2.putText(frame, data["alert"][:70], (8, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            alerts.update(data["detections"], data["alert"])
            info = f"server {data['server_ms']:.0f} ms"
        except (requests.RequestException, ConnectionError, ValueError, KeyError) as e:
            fails += 1
            if fails >= 3:  # 3 failures in a row = connection lost (ignore a single glitch)
                alerts.connection(False)
            cv2.rectangle(frame, (0, 0), (w, 40), (0, 0, 200), -1)
            cv2.putText(frame, "CONNECTION LOST - guidance paused", (10, 27),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            info = e.__class__.__name__
            time.sleep(0.3)

        now = time.time()
        fps = 0.8 * fps + 0.2 / max(now - prev, 1e-6)
        prev = now
        cv2.putText(frame, f"FPS {fps:.1f} | {info}", (w - 260, 60 if fails else 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        n += 1
        if not args.no_window:
            cv2.imshow("Spatial AI - Client", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                Path("screenshots").mkdir(exist_ok=True)
                name = f"screenshots/client_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(name, frame)
                print(f"[screenshot] saved {name}", flush=True)
            if key == ord("q"):
                break
        if args.max_frames and n >= args.max_frames:
            break

    net.close()
    cap.release()
    cv2.destroyAllWindows()
    while alerts.sp.busy:  # let the last sentence finish
        time.sleep(0.1)
    return alerts.log


if __name__ == "__main__":
    main(parse_args())
