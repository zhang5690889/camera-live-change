"""Pure image effects. All functions take/return BGR uint8 frames and never mutate input."""
from __future__ import annotations

import cv2
import numpy as np

# selfie_multiclass_256x256 categories
SEG_BACKGROUND, SEG_HAIR, SEG_BODY_SKIN, SEG_FACE_SKIN, SEG_CLOTHES, SEG_OTHER = range(6)

# FaceMesh landmark indices (478-point model with irises)
LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LEFT_IRIS = [468, 469, 470, 471, 472]   # 468 = centre
RIGHT_IRIS = [473, 474, 475, 476, 477]  # 473 = centre

SKIN_TONES = {  # BGR targets
    "none": None,
    "porcelain": (196, 214, 241),
    "fair": (160, 190, 228),
    "warm": (120, 170, 220),
    "olive": (100, 150, 190),
    "tan": (80, 130, 185),
    "bronze": (55, 100, 150),
    "deep": (40, 70, 110),
}

HAIR_COLORS = {  # BGR targets
    "none": None,
    "black": (20, 20, 25),
    "brown": (30, 60, 100),
    "blonde": (90, 180, 225),
    "red": (30, 50, 170),
    "silver": (200, 200, 200),
    "blue": (180, 80, 30),
    "pink": (180, 120, 240),
    "green": (60, 150, 40),
}


def _soft(mask: np.ndarray, ksize: int) -> np.ndarray:
    ksize = max(1, ksize | 1)
    return cv2.GaussianBlur(mask.astype(np.float32), (ksize, ksize), 0)


def recolor_region(frame: np.ndarray, mask: np.ndarray, target_bgr, strength: float,
                   keep_lightness: float = 1.0) -> np.ndarray:
    """Shift colour of masked region toward target in LAB space while preserving texture.

    mask: float32 [0..1] same HxW as frame.
    keep_lightness: 1.0 keeps original luminance detail; 0.0 moves mean lightness to target.
    """
    if target_bgr is None or strength <= 0 or mask.max() <= 0:
        return frame.copy()
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    tgt = cv2.cvtColor(np.uint8([[target_bgr]]), cv2.COLOR_BGR2LAB).astype(np.float32)[0, 0]
    w = mask > 0.5
    if not w.any():
        return frame.copy()
    mean = lab[w].mean(axis=0)
    out = lab.copy()
    # chroma: move a/b to target
    out[..., 1] += tgt[1] - mean[1]
    out[..., 2] += tgt[2] - mean[2]
    # lightness: shift mean, keep local detail
    out[..., 0] += (tgt[0] - mean[0]) * (1.0 - keep_lightness)
    out = np.clip(out, 0, 255).astype(np.uint8)
    out = cv2.cvtColor(out, cv2.COLOR_LAB2BGR).astype(np.float32)
    a = (mask * strength)[..., None]
    return np.clip(frame * (1 - a) + out * a, 0, 255).astype(np.uint8)


def adjust_skin(frame, seg_mask, tone: str, strength: float, smooth: float = 0.0):
    """Change skin tone and optionally smooth skin (bilateral filter)."""
    skin = np.isin(seg_mask, (SEG_FACE_SKIN, SEG_BODY_SKIN))
    m = _soft(skin, max(5, frame.shape[0] // 60))
    out = recolor_region(frame, m, SKIN_TONES.get(tone), strength, keep_lightness=0.35)
    if smooth > 0 and m.max() > 0:
        d = int(5 + 10 * smooth)
        sm = cv2.bilateralFilter(out, d, 40 + 60 * smooth, 40 + 60 * smooth)
        a = (m * smooth)[..., None]
        out = np.clip(out * (1 - a) + sm * a, 0, 255).astype(np.uint8)
    return out


def recolor_hair(frame, seg_mask, color: str, strength: float):
    hair = seg_mask == SEG_HAIR
    m = _soft(hair, max(5, frame.shape[0] // 80))
    target = HAIR_COLORS.get(color)
    # very light/dark targets need lightness movement, not just chroma
    return recolor_region(frame, m, target, strength, keep_lightness=0.3)


def hair_volume(frame, seg_mask, landmarks_px, amount: float):
    """Crude 'hair style' tweak: radially expand (amount>0) or slim (amount<0) the hair
    region around the head centre. amount in [-1, 1]."""
    if amount == 0 or landmarks_px is None:
        return frame.copy()
    hair = (seg_mask == SEG_HAIR).astype(np.float32)
    if hair.sum() < 50:
        return frame.copy()
    h, w = frame.shape[:2]
    cx, cy = landmarks_px[1]  # nose tip
    face_h = np.ptp(landmarks_px[:, 1])
    region = _soft(cv2.dilate(hair, np.ones((25, 25), np.uint8)), max(31, h // 10))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    dist = np.sqrt(dx * dx + dy * dy) + 1e-3
    # inverse map: sample closer to centre => region grows outward
    scale = 1.0 - 0.25 * amount * region * np.clip(dist / (face_h + 1e-3), 0, 1.5)
    mapx = (cx + dx * scale).astype(np.float32)
    mapy = (cy + dy * scale).astype(np.float32)
    # don't warp the face itself
    face = np.zeros((h, w), np.float32)
    cv2.fillConvexPoly(face, cv2.convexHull(landmarks_px.astype(np.int32)), 1.0)
    face = _soft(face, 31)
    mapx = mapx * (1 - face) + xx * face
    mapy = mapy * (1 - face) + yy * face
    return cv2.remap(frame, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def redirect_gaze(frame, landmarks_px, offset_x: float, offset_y: float, strength: float = 1.0):
    """Move irises within each eye.

    offset_x/offset_y are in units of eye width, relative to the *eye centre*: (0, 0) means
    "look straight at camera" (eye-contact correction). strength blends from the natural
    iris position (0) to the target (1).
    """
    if landmarks_px is None or strength <= 0:
        return frame.copy()
    h, w = frame.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mapx, mapy = xx.copy(), yy.copy()
    for eye_idx, iris_idx in ((LEFT_EYE, LEFT_IRIS), (RIGHT_EYE, RIGHT_IRIS)):
        eye = landmarks_px[eye_idx].astype(np.float32)
        iris_c = landmarks_px[iris_idx[0]].astype(np.float32)
        x0, y0 = eye.min(axis=0)
        x1, y1 = eye.max(axis=0)
        ew = max(x1 - x0, 1.0)
        eye_c = np.array([(x0 + x1) / 2, (y0 + y1) / 2], np.float32)
        target = eye_c + np.array([offset_x, offset_y], np.float32) * ew
        shift = (target - iris_c) * strength
        # clamp so the iris stays inside the eye opening
        shift[0] = np.clip(shift[0], -0.3 * ew, 0.3 * ew)
        shift[1] = np.clip(shift[1], -0.15 * ew, 0.15 * ew)
        if np.abs(shift).max() < 0.3:
            continue
        # eye opening mask (feathered) limits the warp to the eyeball
        m = np.zeros((h, w), np.float32)
        cv2.fillPoly(m, [eye.astype(np.int32)], 1.0)
        m = cv2.erode(m, np.ones((2, 2), np.uint8))
        m = _soft(m, max(3, int(ew * 0.15)))
        # radial falloff around the iris so the whole iris moves rigidly
        r = np.linalg.norm(landmarks_px[iris_idx[1]] - landmarks_px[iris_idx[3]]) / 2 + 1
        d = np.sqrt((xx - iris_c[0] - shift[0]) ** 2 + (yy - iris_c[1] - shift[1]) ** 2)
        fall = np.clip(1.6 - d / (r * 1.6), 0, 1)
        wgt = m * fall
        mapx -= shift[0] * wgt
        mapy -= shift[1] * wgt
    return cv2.remap(frame, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def blur_background(frame, seg_mask, amount: float):
    if amount <= 0:
        return frame.copy()
    person = _soft(seg_mask != SEG_BACKGROUND, 21)[..., None]
    k = int(5 + 50 * amount) | 1
    bg = cv2.GaussianBlur(frame, (k, k), 0)
    return np.clip(frame * person + bg * (1 - person), 0, 255).astype(np.uint8)
