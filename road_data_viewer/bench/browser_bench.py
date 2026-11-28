#!/usr/bin/env python3
"""In-browser paging benchmark: the real index.html in headless Chrome against a running server.

A small proxy serves harness.html on the same origin and forwards everything else to the
viewer (so the browser's per-host connection limit applies as in normal use); the harness
opens a package in an iframe and measures
  step_look  press next, wait until the frame is shown, look 400 ms (x25)
  hold       hold the arrow key at 30 Hz for 2 s: frames advanced / actually drawn
The page only GETs (it never saves unless a frame is edited), but run it on a test root
(HANDOFF.md "安全測試") anyway. --image-delay adds latency to /api/image (slow-disk simulation).

    python3 browser_bench.py --url http://127.0.0.1:8767 --package <pkg> [--start 600] [--image-delay 120]
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def make_proxy(target, delay, result):
    class Proxy(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def forward(self, data=None):
            if delay and self.path.startswith("/api/image"):
                time.sleep(delay)
            headers = {k: v for k, v in self.headers.items() if k.lower() in ("if-none-match", "content-type")}
            req = urllib.request.Request(target + self.path, data=data, headers=headers,
                                         method="POST" if data is not None else "GET")
            try:
                r = urllib.request.urlopen(req)
                status, rh, body = r.status, r.headers, r.read()
            except urllib.error.HTTPError as e:
                status, rh, body = e.code, e.headers, e.read()
            self.send_response(status)
            for k, v in rh.items():
                if k.lower() not in ("server", "date", "connection", "transfer-encoding"):
                    self.send_header(k, v)
            self.end_headers()
            if status != 304:
                self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/__harness"):
                body = (HERE / "harness.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.forward()

        def do_POST(self):
            data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.path == "/__result":
                result.append(json.loads(data))
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.forward(data)

    return Proxy


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8767", help="running Road Data Studio server")
    ap.add_argument("--package", required=True)
    ap.add_argument("--start", type=int, default=600, help="frame index to start paging from")
    ap.add_argument("--image-delay", type=float, default=0, help="extra ms per /api/image")
    ap.add_argument("--chrome", default=CHROME)
    ap.add_argument("--timeout", type=float, default=180)
    args = ap.parse_args()
    result = []
    proxy = ThreadingHTTPServer(("127.0.0.1", 0), make_proxy(args.url.rstrip("/"), args.image_delay / 1000, result))
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    profile = tempfile.mkdtemp(prefix="rds-bench-")  # fresh profile = empty browser cache
    page = f"http://127.0.0.1:{proxy.server_port}/__harness?pkg={quote(args.package)}&start={args.start}"
    chrome = subprocess.Popen([args.chrome, "--headless=new", f"--user-data-dir={profile}",
                               "--window-size=1700,1000", page],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        end = time.time() + args.timeout
        while not result and time.time() < end:
            time.sleep(.5)
    finally:
        chrome.terminate()
        chrome.wait()
        proxy.shutdown()
        shutil.rmtree(profile, ignore_errors=True)
    if not result:
        sys.exit("no result (timeout)")
    print(json.dumps(result[0], indent=1))


if __name__ == "__main__":
    main()
