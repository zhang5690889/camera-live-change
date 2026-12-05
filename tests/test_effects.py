import numpy as np
import pytest

from camlive import effects as fx


def _frame(h=240, w=320, color=(120, 140, 160)):
    return np.full((h, w, 3), color, np.uint8)


def _seg(h=240, w=320):
    seg = np.zeros((h, w), np.uint8)
    seg[20:80, 100:220] = fx.SEG_HAIR
    seg[80:180, 110:210] = fx.SEG_FACE_SKIN
    return seg


def test_recolor_noop_when_none():
    f = _frame()
    out = fx.recolor_hair(f, _seg(), "none", 1.0)
    assert np.array_equal(out, f)


def test_hair_recolor_only_changes_hair():
    f, seg = _frame(), _seg()
    out = fx.recolor_hair(f, seg, "blue", 1.0)
    assert not np.array_equal(out[40:60, 140:180], f[40:60, 140:180])
    # far background untouched
    assert np.array_equal(out[200:, :50], f[200:, :50])
    # blue channel dominant in hair
    hair_px = out[50, 160].astype(int)
    assert hair_px[0] > hair_px[2]


def test_skin_tone_darkens_for_deep():
    f, seg = _frame(color=(170, 200, 235)), _seg()
    out = fx.adjust_skin(f, seg, "deep", 1.0)
    assert out[130, 160].mean() < f[130, 160].mean() - 20
    assert np.array_equal(out[0:10, 0:10], f[0:10, 0:10])


def test_input_not_mutated():
    f, seg = _frame(), _seg()
    before = f.copy()
    fx.adjust_skin(f, seg, "tan", 1.0, smooth=0.5)
    fx.recolor_hair(f, seg, "red", 1.0)
    fx.blur_background(f, seg, 0.5)
    assert np.array_equal(f, before)


def _eye_landmarks(h=240, w=320):
    """Synthetic 478-point landmark set with a single eye pair drawn on a frame."""
    lm = np.tile(np.array([[w / 2, h / 2]], np.float32), (478, 1))
    for eye, iris, cx in ((fx.LEFT_EYE, fx.LEFT_IRIS, 110), (fx.RIGHT_EYE, fx.RIGHT_IRIS, 210)):
        angles = np.linspace(0, 2 * np.pi, len(eye), endpoint=False)
        lm[eye] = np.stack([cx + 30 * np.cos(angles), 120 + 12 * np.sin(angles)], 1)
        lm[iris[0]] = (cx, 120)
        lm[iris[1:]] = [(cx + 8, 120), (cx, 112), (cx - 8, 120), (cx, 128)]
    return lm


def test_gaze_moves_iris():
    f = _frame(color=(230, 230, 230))
    lm = _eye_landmarks()
    import cv2
    for c in (110, 210):
        cv2.circle(f, (c, 120), 8, (20, 20, 20), -1)
    out = fx.redirect_gaze(f, lm, offset_x=0.25, offset_y=0, strength=1.0)
    for c in (110, 210):
        row = out[120, c - 30:c + 30, 0].astype(int)
        dark_center = np.mean(np.where(row < 100)[0]) + c - 30
        assert dark_center > c + 3, f"iris should move right, got {dark_center}"
    # outside eyes untouched
    assert np.array_equal(out[:60], f[:60])


def test_gaze_centre_is_noop_when_already_centred():
    f = _frame()
    out = fx.redirect_gaze(f, _eye_landmarks(), 0, 0, 1.0)
    assert np.array_equal(out, f)


def test_blur_background_keeps_person():
    rng = np.random.default_rng(0)
    f = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    seg = _seg()
    out = fx.blur_background(f, seg, 1.0)
    assert np.abs(out[130, 160].astype(int) - f[130, 160]).max() < 3
    assert out[220:, :40].std() < f[220:, :40].std() / 2


@pytest.mark.parametrize("amount", [-0.8, 0.8])
def test_hair_volume_changes_hair_only(amount):
    import cv2
    f = _frame()
    seg = _seg()
    f[seg == fx.SEG_HAIR] = (30, 30, 30)
    lm = _eye_landmarks()
    lm[1] = (160, 130)
    lm[:16] = [(110 + i * 6, 90 + (i % 4) * 25) for i in range(16)]
    out = fx.hair_volume(f, seg, lm, amount)
    dark_before = (f[..., 0] < 60).sum()
    dark_after = (out[..., 0] < 60).sum()
    assert (dark_after > dark_before) if amount > 0 else (dark_after < dark_before)
