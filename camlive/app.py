"""camlive: real webcam -> effects -> virtual camera (select it in Zoom / Meet / Teams).

Controls: a local web panel at http://127.0.0.1:8765 plus a preview window.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from dataclasses import fields
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

from . import effects
from .pipeline import Processor, Settings

UI_HTML = (Path(__file__).parent / "ui.html").read_text()


class SharedSettings:
    def __init__(self, s: Settings):
        self._s = s
        self._lock = threading.Lock()

    def get(self) -> Settings:
        with self._lock:
            return Settings(**self._s.to_dict())

    def update(self, data: dict) -> Settings:
        with self._lock:
            types = {f.name: f.type for f in fields(Settings)}
            for k, v in data.items():
                if k not in types:
                    continue
                t = types[k]
                if t in (bool, "bool"):
                    v = v in (True, "true", "1", 1, "on")
                elif t in (float, "float"):
                    v = float(v)
                else:
                    v = str(v)
                    valid = effects.SKIN_TONES if k == "skin_tone" else effects.HAIR_COLORS
                    if v not in valid:
                        continue
                setattr(self._s, k, v)
            return Settings(**self._s.to_dict())


def make_handler(shared: SharedSettings, stats: dict):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            b = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/":
                self._send(200, UI_HTML, "text/html; charset=utf-8")
            elif self.path == "/api/settings":
                self._send(200, json.dumps({
                    "settings": shared.get().to_dict(),
                    "options": {"skin_tone": list(effects.SKIN_TONES),
                                "hair_color": list(effects.HAIR_COLORS)},
                    "stats": stats}))
            else:
                self._send(404, "{}")

        def do_POST(self):
            if self.path != "/api/settings":
                return self._send(404, "{}")
            n = int(self.headers.get("Content-Length", 0))
            try:
                data = json.loads(self.rfile.read(n) or b"{}")
                s = shared.update(data)
            except (ValueError, TypeError) as e:
                return self._send(400, json.dumps({"error": str(e)}))
            self._send(200, json.dumps({"settings": s.to_dict()}))

    return H


def open_virtual_cam(w, h, fps, device=None):
    try:
        import pyvirtualcam
        cam = pyvirtualcam.Camera(w, h, fps, fmt=pyvirtualcam.PixelFormat.BGR, device=device)
        print(f"[camlive] virtual camera: {cam.device}  -> pick it in your meeting app")
        return cam
    except Exception as e:  # noqa: BLE001
        print(f"[camlive] WARNING: no virtual camera available ({e}).\n"
              "          Install OBS Studio and click 'Start Virtual Camera' once (then stop it\n"
              "          and quit OBS) to install the driver. Running preview-only for now.")
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--camera", type=int, default=0, help="input webcam index")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--no-virtualcam", action="store_true")
    ap.add_argument("--vcam-device", default=None)
    ap.add_argument("--input-video", default=None, help="use a video/image file instead of webcam")
    args = ap.parse_args(argv)

    shared = SharedSettings(Settings(mirror=False))
    stats = {"fps": 0.0, "proc_ms": 0.0, "virtual_camera": None}
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(shared, stats))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"[camlive] control panel: http://127.0.0.1:{args.port}")

    src = args.input_video if args.input_video else args.camera
    cap = cv2.VideoCapture(src)
    if args.input_video is None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, args.fps)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("[camlive] could not read from camera. On macOS grant Camera access to "
                         "your terminal app in System Settings > Privacy & Security > Camera.")
    h, w = frame.shape[:2]
    vcam = None if args.no_virtualcam else open_virtual_cam(w, h, args.fps, args.vcam_device)
    stats["virtual_camera"] = vcam.device if vcam else None

    proc = Processor(video_mode=True)
    t_last, n = time.time(), 0
    try:
        while True:
            if not ok:
                if args.input_video:  # loop file input
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                    if not ok:
                        break
                else:
                    break
            t0 = time.time()
            out = proc.process(frame, shared.get())
            stats["proc_ms"] = round((time.time() - t0) * 1000, 1)
            if vcam:
                vcam.send(out)
            if not args.no_preview:
                cv2.imshow("camlive preview (q to quit)", out)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            elif vcam:
                vcam.sleep_until_next_frame()
            n += 1
            if time.time() - t_last >= 1:
                stats["fps"] = round(n / (time.time() - t_last), 1)
                t_last, n = time.time(), 0
            ok, frame = cap.read()
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        proc.close()
        if vcam:
            vcam.close()
        srv.shutdown()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
