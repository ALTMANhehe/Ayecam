"""Local HTTP API / viewer server for Ayecam."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

API_PORT = 8765


def start_http_api_server(qt):
    """Start the local control/preview HTTP server for a running AyecamQt."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send_json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_text(self, code, text):
            body = text.encode()
            self.send_response(code)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, code, html):
            body = html.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_mjpeg(self):
            boundary = b"--frame"
            self.send_response(200)
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    frame = qt.state.get("latest_output")
                    if frame is None:
                        frame = qt.state.get("latest_preview")
                    if frame is None:
                        # no frame yet: send a tiny black placeholder occasionally
                        time.sleep(0.05)
                        continue
                    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    if not ok:
                        time.sleep(0.05)
                        continue
                    jpg = buf.tobytes()
                    self.wfile.write(boundary + b"\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode())
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                    time.sleep(1.0 / 30.0)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
                return
            except Exception:
                return

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            qt.api_signal.emit(f"GET {path}")
            try:
                if path == "/":
                    self._send_text(200, "Ayecam API OK")
                elif path == "/viewer":
                    html = """<!doctype html>
<html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<title>Ayecam Viewer</title>
<style>
  html,body{height:100%;margin:0;background:#111;color:#eee;font-family:sans-serif}
  .wrap{height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px}
  img{max-width:96vw;max-height:90vh;background:#000;border:1px solid #333;border-radius:8px}
  .hint{font-size:13px;opacity:.8}
</style></head>
<body><div class='wrap'>
  <img src='/video.mjpg' alt='Ayecam feed'>
  <div class='hint'>Ayecam live preview — use this URL in OBS Browser Source: <code>/viewer</code> (or <code>/video.mjpg</code>)</div>
</div></body></html>"""
                    self._send_html(200, html)
                elif path in ("/video.mjpg", "/video.mjp", "/video", "/mjpg"):
                    qt.api_signal.emit(f"GET {path} (stream)")
                    self._send_mjpeg()
                elif path == "/favicon.ico":
                    self.send_response(204)
                    self.end_headers()
                elif path == "/api/status":
                    with qt.state["lock"]:
                        st = qt.state
                        active = [n for n, on in st["effect_toggles"].items() if on]
                        running = st["running"]
                        cam = st["camera_index"]
                        selector = st.get("selector_mode", "preview")
                    self._send_json(200, {
                        "status": "ok",
                        "running": running,
                        "camera": cam,
                        "vcam_device": qt.settings.get("vcam_device", "/dev/video10"),
                        "selector_mode": selector,
                        "active_effects": active,
                        "effects": qt.effect_names,
                        "sounds": sorted(qt.sounds.keys()),
                    })
                else:
                    self._send_json(404, {"error": "not found", "path": path})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            qt.api_signal.emit(f"POST {path}")
            try:
                if path == "/api/effect":
                    n = int(self.headers.get("Content-Length", 0) or 0)
                    raw = self.rfile.read(n) if n else b"{}"
                    try:
                        data = json.loads(raw.decode() or "{}")
                    except Exception:
                        data = {}
                    name = str(data.get("name", "")).strip()
                    action = str(data.get("action", "toggle")).strip().lower()
                    if not name:
                        self._send_json(400, {"error": "missing 'name'"})
                        return
                    if name not in qt.effect_names:
                        self._send_json(404, {"error": f"unknown effect: {name}"})
                        return
                    with qt.state["lock"]:
                        if action == "on":
                            qt.state["effect_toggles"][name] = True
                            qt.state["gesture_state"][name]["pressed"] = True
                        elif action == "off":
                            qt.state["effect_toggles"][name] = False
                            qt.state["gesture_state"][name]["pressed"] = False
                        elif action == "toggle":
                            cur = bool(qt.state["effect_toggles"].get(name, False))
                            qt.state["effect_toggles"][name] = not cur
                            qt.state["gesture_state"][name]["pressed"] = not cur
                        else:
                            self._send_json(400, {"error": "action must be on|off|toggle"})
                            return
                        val = bool(qt.state["effect_toggles"].get(name, False))
                    self._send_json(200, {"ok": True, "effect": name, "active": val})
                elif path == "/api/sound":
                    n = int(self.headers.get("Content-Length", 0) or 0)
                    raw = self.rfile.read(n) if n else b"{}"
                    try:
                        data = json.loads(raw.decode() or "{}")
                    except Exception:
                        data = {}
                    name = str(data.get("name", "")).strip()
                    if not name:
                        self._send_json(400, {"error": "missing 'name'"})
                        return
                    ok = qt.play_sound(name)
                    if ok:
                        self._send_json(200, {"ok": True, "sound": name})
                    else:
                        self._send_json(404, {"error": f"sound not found: {name}"})
                else:
                    self._send_json(404, {"error": "not found", "path": path})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    try:
        qt.http_server = ThreadingHTTPServer(("127.0.0.1", API_PORT), Handler)
        threading.Thread(target=qt.http_server.serve_forever, daemon=True).start()
        qt._log(f"HTTP API listening on http://127.0.0.1:{API_PORT}")
        qt._log(f"Viewer: http://127.0.0.1:{API_PORT}/viewer (use as OBS Browser Source)")
    except OSError as exc:
        qt._log(f"WARNING: HTTP API unavailable ({exc})")
