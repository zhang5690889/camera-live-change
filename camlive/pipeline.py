"""Frame processing pipeline: runs MediaPipe models and applies effects per settings."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from . import effects

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
FACE_MODEL = MODEL_DIR / "face_landmarker.task"
SEG_MODEL = MODEL_DIR / "selfie_multiclass_256x256.tflite"


@dataclass
class Settings:
    gaze_enabled: bool = False
    gaze_x: float = 0.0        # -0.3..0.3, eye widths; 0 = straight at camera
    gaze_y: float = 0.0        # -0.15..0.15
    gaze_strength: float = 0.8
    skin_tone: str = "none"
    skin_strength: float = 0.5
    skin_smooth: float = 0.0
    hair_color: str = "none"
    hair_strength: float = 0.6
    hair_volume: float = 0.0   # -1..1
    bg_blur: float = 0.0
    mirror: bool = False

    def to_dict(self):
        return asdict(self)


class Processor:
    def __init__(self, video_mode: bool = True):
        mode = vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE
        self.video_mode = video_mode
        self.face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(FACE_MODEL)),
            running_mode=mode, num_faces=1))
        self.seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(SEG_MODEL)),
            running_mode=mode, output_category_mask=True, output_confidence_masks=False))
        self._ts = 0

    def close(self):
        self.face.close()
        self.seg.close()

    def analyze(self, frame_bgr: np.ndarray, need_face: bool, need_seg: bool):
        h, w = frame_bgr.shape[:2]
        img = mp.Image(image_format=mp.ImageFormat.SRGB,
                       data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        self._ts += 33
        landmarks = seg = None
        if need_face:
            res = (self.face.detect_for_video(img, self._ts) if self.video_mode
                   else self.face.detect(img))
            if res.face_landmarks:
                landmarks = np.array([(p.x * w, p.y * h) for p in res.face_landmarks[0]],
                                     np.float32)
        if need_seg:
            res = (self.seg.segment_for_video(img, self._ts) if self.video_mode
                   else self.seg.segment(img))
            seg = res.category_mask.numpy_view().copy()
            if seg.shape[:2] != (h, w):
                seg = cv2.resize(seg, (w, h), interpolation=cv2.INTER_NEAREST)
        return landmarks, seg

    def process(self, frame: np.ndarray, s: Settings) -> np.ndarray:
        if s.mirror:
            frame = cv2.flip(frame, 1)
        need_seg = (s.skin_tone != "none" or s.skin_smooth > 0 or s.hair_color != "none"
                    or s.hair_volume != 0 or s.bg_blur > 0)
        need_face = s.gaze_enabled or s.hair_volume != 0
        if not (need_seg or need_face):
            return frame
        lm, seg = self.analyze(frame, need_face, need_seg)
        out = frame
        if seg is not None:
            if s.bg_blur > 0:
                out = effects.blur_background(out, seg, s.bg_blur)
            if s.hair_volume != 0:
                out = effects.hair_volume(out, seg, lm, s.hair_volume)
            if s.hair_color != "none":
                out = effects.recolor_hair(out, seg, s.hair_color, s.hair_strength)
            if s.skin_tone != "none" or s.skin_smooth > 0:
                out = effects.adjust_skin(out, seg, s.skin_tone, s.skin_strength, s.skin_smooth)
        if s.gaze_enabled and lm is not None:
            out = effects.redirect_gaze(out, lm, s.gaze_x, s.gaze_y, s.gaze_strength)
        return out
