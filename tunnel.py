"""
tunnel.py - A public https link to the laptop server, so ANY phone (Android or iPhone, any network)
can open the phone app: no same-Wi-Fi rule, no firewall setting, no certificate warning.

Uses Cloudflare's free "quick tunnel" (no account). The program `cloudflared` is downloaded once
into tools/ (about 50 MB). The link changes every time it starts.

    python tunnel.py              (server already running on port 8000)
Normally you do not run this yourself: `python run.py --phone` starts everything.
"""
import platform
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOOLS = ROOT / "tools"
LINK_FILE = ROOT / "phone_link.txt"
BASE = "https://github.com/cloudflare/cloudflared/releases/latest/download/"


def cloudflared_path():
    found = shutil.which("cloudflared")
    if found:
        return found
    system, machine = platform.system(), platform.machine().lower()
    if system == "Windows":
        name, url = "cloudflared.exe", BASE + "cloudflared-windows-amd64.exe"
    elif system == "Linux":
        arch = "arm64" if machine in ("aarch64", "arm64") else "amd64"
        name, url = "cloudflared", BASE + f"cloudflared-linux-{arch}"
    else:
        raise SystemExit("On a Mac install it once with:  brew install cloudflared")
    exe = TOOLS / name
    if not exe.exists():
        TOOLS.mkdir(exist_ok=True)
        print(f"[tunnel] Downloading cloudflared (once, ~50 MB) ...", flush=True)
        tmp = exe.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(exe)
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return str(exe)


def start(port=8000, timeout=60, tries=3):
    """Start the tunnel (retries: Cloudflare sometimes refuses a new quick tunnel for a moment).
    Returns (process, public_url)."""
    for attempt in range(1, tries + 1):
        try:
            return _start_once(port, timeout)
        except RuntimeError as e:
            print(f"[tunnel] attempt {attempt}/{tries} failed: {e}", flush=True)
            if attempt < tries:
                time.sleep(5 * attempt)
    raise SystemExit("[tunnel] Could not create the public link. Check the internet (try the phone hotspot) "
                     "and run again. The laptop dashboard still works: http://127.0.0.1:%d" % port)


def _start_once(port, timeout):
    exe = cloudflared_path()
    proc = subprocess.Popen([exe, "tunnel", "--no-autoupdate", "--url", f"http://localhost:{port}"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    found = {}
    lines = []

    def read():
        for line in proc.stdout:
            lines.append(line.strip())
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
            if m and "url" not in found:
                found["url"] = m.group(0)
    threading.Thread(target=read, daemon=True).start()
    t0 = time.time()
    while "url" not in found:
        if proc.poll() is not None:
            time.sleep(0.3)
            last = [l for l in lines if "ERR" in l or "error" in l.lower()][-2:] or lines[-2:]
            raise RuntimeError("cloudflared stopped: " + (" | ".join(last) or "no message"))
        if time.time() - t0 > timeout:
            proc.terminate()
            raise RuntimeError(f"no link after {timeout} s")
        time.sleep(0.3)
    url = found["url"] + "/app"
    LINK_FILE.write_text(url)
    return proc, url


def print_qr(url):
    try:
        import qrcode
        qr = qrcode.QRCode(border=1)
        qr.add_data(url)
        qr.make()
        qr.print_ascii(invert=True)
    except Exception:
        pass   # the link is printed anyway


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    proc, url = start(port)
    print(f"\n PHONE APP (any phone, any network):  {url}\n", flush=True)
    print_qr(url)
    print(" Scan the QR code with the phone camera, or open the link in Chrome / Safari.")
    print(" Also shown at http://127.0.0.1:%d/phone . Press Ctrl+C to stop.\n" % port, flush=True)
    try:
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
    finally:
        LINK_FILE.unlink(missing_ok=True)
