from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import time
from typing import Optional

import numpy as np

from ..utils.types import HandResult
from ..vision.hand_tracker import HandTracker
from ..vision.finger_features import FingerFeatureExtractor
from ..utils.camera import VideoCaptureContext
from ..vision.visualizer import Visualizer


@dataclass
class TaskConfig:
    duration_seconds: int
    camera_index: int


class AttentionTask(abstractmethod):
    @abstractmethod
    def name(self) -> str:  # pragma: no cover - interface
        raise NotImplementedError

    @abstractmethod
    def step(self, fv) -> float:  # returns score increment (could be negative)
        raise NotImplementedError

    def run(self, cfg: TaskConfig) -> float:
        tracker = HandTracker()
        extractor = FingerFeatureExtractor()
        visualizer = Visualizer()
        score = 0.0
        start = time.time()
        with VideoCaptureContext(cfg.camera_index) as cap:
            for frame_bgr in cap.frames():
                result: HandResult = tracker.process(frame_bgr)
                if result.landmarks is not None:
                    fv = extractor.extract(result)
                    score += float(self.step(fv))
                frame_vis = visualizer.draw(frame_bgr, result, extractor)
                if visualizer.show(frame_vis):
                    break
                if (time.time() - start) > cfg.duration_seconds:
                    break
        return float(score)


