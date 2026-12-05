"""Integration tests on a real portrait (downloaded once from MediaPipe's public assets)."""
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import pytest

from camlive.pipeline import Processor, Settings
from camlive import app

PORTRAIT_URL = "https://storage.googleapis.com/mediapipe-assets/portrait.jpg"
CACHE = Path(__file__).parent / ".cache" / "portrait.jpg"


@pytest.fixture(scope="module")
def portrait():
    if not CACHE.exists():
        CACHE.parent.mkdir(exist_ok=True)
        try:
            urllib.request.urlretrieve(PORTRAIT_URL, CACHE)
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"cannot download test portrait: {e}")
    return cv2.resize(cv2.imread(str(CACHE)), (640, 800))


@pytest.fixture(scope="module")
def proc():
    p = Processor(video_mode=False)
    yield p
    p.close()


def test_models_find_face_hair_skin(proc, portrait):
    lm, seg = proc.analyze(portrait, True, True)
    assert lm is not None and lm.shape == (478, 2)
    counts = np.bincount(seg.ravel(), minlength=6)
    assert counts[1] > 1000 and counts[3] > 5000  # hair, face skin


def test_passthrough_when_nothing_enabled(proc, portrait):
    assert np.array_equal(proc.process(portrait, Settings()), portrait)


def test_all_effects_change_frame(proc, portrait):
    s = Settings(gaze_enabled=True, gaze_x=0.25, skin_tone="tan", skin_smooth=0.3,
                 hair_color="red", hair_volume=0.4, bg_blur=0.4)
    out = proc.process(portrait, s)
    assert out.shape == portrait.shape and out.dtype == np.uint8
    assert np.abs(out.astype(int) - portrait).mean() > 2


def test_gaze_only_touches_eye_region(proc, portrait):
    lm, _ = proc.analyze(portrait, True, False)
    out = proc.process(portrait, Settings(gaze_enabled=True, gaze_x=0.3, gaze_strength=1))
    diff = np.abs(out.astype(int) - portrait).sum(2) > 0
    ys, xs = np.nonzero(diff)
    assert len(ys) > 50
    eyes = lm[[33, 133, 362, 263, 159, 145, 386, 374]]
    assert ys.min() >= eyes[:, 1].min() - 15 and ys.max() <= eyes[:, 1].max() + 15


def test_video_mode_runs_sequence(portrait):
    p = Processor(video_mode=True)
    try:
        for _ in range(5):
            out = p.process(portrait, Settings(gaze_enabled=True, hair_color="blonde"))
        assert out.shape == portrait.shape
    finally:
        p.close()


def test_control_api_roundtrip():
    shared = app.SharedSettings(Settings())
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.make_handler(shared, {"fps": 0}))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert b"camlive" in urllib.request.urlopen(base + "/").read()
        req = urllib.request.Request(base + "/api/settings", method="POST", data=json.dumps(
            {"gaze_enabled": True, "gaze_x": "0.2", "hair_color": "pink",
             "skin_tone": "bogus", "unknown": 1}).encode())
        s = json.loads(urllib.request.urlopen(req).read())["settings"]
        assert s["gaze_enabled"] is True and s["gaze_x"] == 0.2
        assert s["hair_color"] == "pink" and s["skin_tone"] == "none"
        got = json.loads(urllib.request.urlopen(base + "/api/settings").read())
        assert "blonde" in got["options"]["hair_color"]
    finally:
        srv.shutdown()
