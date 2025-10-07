from __future__ import annotations

from typing import Optional
import csv
import cv2
import numpy as np
import mediapipe as mp

from ..utils.types import HandResult
from .finger_features import FingerFeatureExtractor


class Visualizer:
    def __init__(self, write_csv_path: Optional[str] = None) -> None:
        self._mp_draw = mp.solutions.drawing_utils
        self._mp_styles = mp.solutions.drawing_styles
        self._hand_conn = mp.solutions.hands.HAND_CONNECTIONS
        self._writer = None
        if write_csv_path is not None:
            self._writer = csv.writer(open(write_csv_path, "w", newline="", encoding="utf-8"))
            self._writer.writerow([
                "frame", "angles_thumb", "angles_index", "angles_middle", "angles_ring", "angles_pinky",
                "open_thumb", "open_index", "open_middle", "open_ring", "open_pinky",
                "tip_dists...",
            ])

    def draw(self, frame_bgr: np.ndarray, result: HandResult, extractor: FingerFeatureExtractor) -> np.ndarray:
        out = frame_bgr.copy()
        if result.landmarks is None:
            cv2.putText(out, "No hand", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            return out

        # Draw landmarks
        h, w = out.shape[:2]
        lm_list = []
        for (x, y) in result.landmarks.xy.astype(int):
            lm_list.append(mp.framework.formats.landmark_pb2.NormalizedLandmark(x=float(x)/w, y=float(y)/h))
        landmark_proto = mp.framework.formats.landmark_pb2.NormalizedLandmarkList(landmark=lm_list)
        self._mp_draw.draw_landmarks(
            out,
            landmark_proto,
            self._hand_conn,
            self._mp_styles.get_default_hand_landmarks_style(),
            self._mp_styles.get_default_hand_connections_style(),
        )

        # Features
        fv = extractor.extract(result)
        text = f"ang: {[int(a) for a in fv.angles_deg]} open: {fv.is_open}"
        cv2.putText(out, text, (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        if self._writer is not None:
            row = [result.frame_index, *fv.angles_deg, *fv.is_open, *fv.tip_distances]
            self._writer.writerow(row)

        return out

    def show(self, frame_bgr: np.ndarray) -> bool:
        cv2.imshow("AHA", frame_bgr)
        key = cv2.waitKey(1) & 0xFF
        return key == 27 or key == ord('q')


