"""
run.py - ONE command to start the whole Spatial Vision AI system.

    python run.py                  Everything on this laptop: AI server + browser dashboard
                                   + webcam client + voice alerts.            <- use this for the demo
    python run.py --standalone     No server: one program, two OpenCV windows + voice
                                   (the synopsis version; also the fallback if the network misbehaves).
    python run.py --server-only    Cloud / second laptop: AI server + dashboard only.
    python run.py --client-only --server http://192.168.1.5:8000
                                   Camera device: sends frames to that server, speaks the alerts.
    python run.py --phone          AI server + a public link and QR code: ANY phone (Android or iPhone,
                                   any network) opens the phone app. Best for presentations.

Common options:
    --camera 1          second webcam (or a video file path)
    --tts offline       voice without internet (default: Google voice, offline fallback)
    --model yolov8s.pt  bigger detector (more accurate, slower)
    --no-face-dir       turn off face direction (higher FPS)
    --gender-model X    insightface (default) | googlenet | none
    --backend onnx      ONNX Runtime models: ~1.3x faster overall (run `python export_onnx.py` once)
    --depth midas       original MiDaS depth (default: metric = Depth Anything V2, distances in metres)
    --ws                client <-> server over one WebSocket instead of HTTP POST per frame
    Phone app:          python server.py --https  (see README, "Phone app")
    --port 8000         server port

Keys: 'q' in the video window quits (the server is stopped for you), 's' saves a screenshot
      to the screenshots/ folder. Ctrl+C in this terminal also stops everything.
"""
import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def server_alive(url):
    try:
        with urllib.request.urlopen(url + "/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def start_server(a):
    cmd = [PY, str(ROOT / "server.py"), "--port", str(a.port), "--model", a.model]
    if a.no_face_dir:
        cmd.append("--no-face-dir")
    cmd += ["--gender-model", a.gender_model, "--backend", a.backend, "--depth", a.depth]
    return subprocess.Popen(cmd, cwd=ROOT)


def wait_for_server(url, proc, limit=600):
    print(f"[run] Waiting for the AI server to load the models (first run downloads them)...", flush=True)
    t0 = time.time()
    while time.time() - t0 < limit:
        if proc is not None and proc.poll() is not None:
            raise SystemExit("[run] The server stopped while starting. Read the error above.")
        if server_alive(url):
            print(f"[run] Server ready after {time.time() - t0:.0f} s", flush=True)
            return
        time.sleep(1)
    raise SystemExit(f"[run] Server did not start within {limit} s.")


def client_cmd(a, server_url):
    cmd = [PY, str(ROOT / "client.py"), "--server", server_url, "--camera", str(a.camera), "--tts", a.tts]
    if a.ws:
        cmd.append("--ws")
    if a.no_window:
        cmd.append("--no-window")
    if a.max_frames:
        cmd += ["--max-frames", str(a.max_frames)]
    return cmd


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--standalone", action="store_true")
    mode.add_argument("--server-only", action="store_true")
    mode.add_argument("--client-only", action="store_true")
    mode.add_argument("--phone", action="store_true", help="server + public phone link with QR code")
    p.add_argument("--server", help="server URL for --client-only")
    p.add_argument("--camera", default="0")
    p.add_argument("--tts", default="auto", choices=["auto", "gtts", "offline", "none"])
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--no-face-dir", action="store_true")
    p.add_argument("--gender-model", default="insightface", choices=["insightface", "googlenet", "none"])
    p.add_argument("--backend", default="torch", choices=["torch", "onnx"])
    p.add_argument("--depth", default="metric", choices=["metric", "midas"])
    p.add_argument("--ws", action="store_true", help="client talks to the server over WebSocket")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true", help="do not open the dashboard")
    p.add_argument("--no-window", action="store_true", help=argparse.SUPPRESS)  # testing
    p.add_argument("--max-frames", type=int, default=0, help=argparse.SUPPRESS)  # testing
    a = p.parse_args()
    os.chdir(ROOT)

    # Any stop signal (not only Ctrl+C) goes through the same cleanup, so the server never
    # keeps running in the background holding the port.
    def _stop(*_):
        raise KeyboardInterrupt
    for name in ("SIGTERM", "SIGBREAK", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _stop)

    if a.standalone:
        cmd = [PY, "main.py", "--camera", str(a.camera), "--tts", a.tts, "--model", a.model,
               "--gender-model", a.gender_model, "--backend", a.backend, "--depth", a.depth]
        if a.no_face_dir:
            cmd.append("--no-face-dir")
        sys.exit(subprocess.call(cmd))

    if a.client_only:
        if not a.server:
            p.error("--client-only needs --server http://<server-ip>:<port>")
        sys.exit(subprocess.call(client_cmd(a, a.server)))

    url = f"http://127.0.0.1:{a.port}"
    server = None
    try:
        if server_alive(url):
            print(f"[run] A server is already running on port {a.port} - reusing it.")
        else:
            server = start_server(a)
            wait_for_server(url, server)
        if a.phone:
            import tunnel
            print("[run] Creating the public phone link ...", flush=True)
            tun, link = tunnel.start(a.port)
            print(f"\n  PHONE APP (any phone, any network):  {link}\n", flush=True)
            tunnel.print_qr(link)
            print("  Scan the QR code, or open the link in Chrome / Safari. QR on screen: "
                  f"{url}/phone\n  Press Ctrl+C here to stop everything.\n", flush=True)
            if not a.no_browser:
                webbrowser.open(url + "/phone")
            try:
                server.wait() if server else tun.wait()
            finally:
                tun.terminate()
                tunnel.LINK_FILE.unlink(missing_ok=True)
            return
        if not a.no_browser:
            webbrowser.open(url)
        if a.server_only:
            print("[run] Server-only mode. Press Ctrl+C to stop.")
            server.wait() if server else input("Press Enter to exit.")
            return
        code = subprocess.call(client_cmd(a, url))
        print(f"[run] Client closed (code {code}).")
    except KeyboardInterrupt:
        print("\n[run] Stopping...")
    finally:
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
            print("[run] Server stopped.")


if __name__ == "__main__":
    main()
