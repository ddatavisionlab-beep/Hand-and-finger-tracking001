from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np


@dataclass
class HandLandmarks:
    # xy in pixel coords, z is relative depth if available
    xy: np.ndarray  # shape (21, 2)
    z: Optional[np.ndarray] = None  # shape (21,)


@dataclass
class HandResult:
    frame_index: int
    landmarks: Optional[HandLandmarks]
    handedness: Optional[str]  # "Left" or "Right" if available


@dataclass
class FeatureVector:
    # Minimal but expressive feature set describing finger relations
    # Angles at joints + tip distances, normalized by hand size
    angles_deg: Tuple[float, ...]
    tip_distances: Tuple[float, ...]
    is_open: Tuple[int, ...]  # 5 bits for thumb->pinky


