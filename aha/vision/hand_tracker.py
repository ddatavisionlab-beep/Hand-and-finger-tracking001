from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import mediapipe as mp

from ..utils.types import HandLandmarks, HandResult


class HandTracker:
    def __init__(self) -> None:
        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._frame_index = 0

    def process(self, frame_bgr: np.ndarray) -> HandResult:
        self._frame_index += 1
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self._hands.process(frame_rgb)

        if not results.multi_hand_landmarks:
            return HandResult(frame_index=self._frame_index, landmarks=None, handedness=None)

        landmarks = results.multi_hand_landmarks[0]
        handedness = None
        if results.multi_handedness:
            handedness = results.multi_handedness[0].classification[0].label

        h, w = frame_bgr.shape[:2]
        xy = []
        z = []
        for lm in landmarks.landmark:
            x = int(lm.x * w)
            y = int(lm.y * h)
            xy.append([x, y])
            z.append(lm.z)
        xy_arr = np.asarray(xy, dtype=np.float32)
        z_arr = np.asarray(z, dtype=np.float32)

        return HandResult(
            frame_index=self._frame_index,
            landmarks=HandLandmarks(xy=xy_arr, z=z_arr),
            handedness=handedness,
        )


