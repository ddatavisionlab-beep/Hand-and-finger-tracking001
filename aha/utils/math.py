from __future__ import annotations

from typing import Iterable, Tuple
import math
import numpy as np


def normalize_vector(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    if norm == 0:
        return v
    return v / norm


def angle_between_vectors(v1: np.ndarray, v2: np.ndarray) -> float:
    v1n = normalize_vector(v1)
    v2n = normalize_vector(v2)
    dot = np.clip(float(np.dot(v1n, v2n)), -1.0, 1.0)
    return float(math.degrees(math.acos(dot)))


def pairwise_distances(points: np.ndarray) -> np.ndarray:
    # points: (N, 2 or 3)
    diff = points[:, None, :] - points[None, :, :]
    return np.linalg.norm(diff, axis=-1)


def hand_scale(landmarks_xy: np.ndarray) -> float:
    # Use median distance from wrist to fingertips as size proxy
    # landmarks 0 wrist, 4 thumb_tip, 8 index_tip, 12 middle_tip, 16 ring_tip, 20 pinky_tip
    wrist = landmarks_xy[0]
    tips_idx = [4, 8, 12, 16, 20]
    dists = [np.linalg.norm(landmarks_xy[i] - wrist) for i in tips_idx]
    return float(np.median(dists) + 1e-6)


def normalize_by_hand_size(values: Iterable[float], size: float) -> Tuple[float, ...]:
    return tuple(float(v) / float(size) for v in values)


