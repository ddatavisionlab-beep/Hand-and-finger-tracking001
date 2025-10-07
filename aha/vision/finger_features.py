from __future__ import annotations

from typing import Tuple
import numpy as np

from ..utils.math import angle_between_vectors, hand_scale, normalize_by_hand_size
from ..utils.types import FeatureVector, HandResult


class FingerFeatureExtractor:
    TIP_IDXS = [4, 8, 12, 16, 20]
    # Joints per finger as (base, middle, tip) landmark triplets for angle at middle joint
    JOINT_TRIPLETS = [
        (1, 2, 4),   # thumb (approx MCP, IP, tip via 2 as middle)
        (5, 6, 8),   # index (MCP, PIP, tip)
        (9, 10, 12), # middle
        (13, 14, 16),# ring
        (17, 18, 20) # pinky
    ]

    def extract(self, result: HandResult) -> FeatureVector:
        assert result.landmarks is not None
        xy = result.landmarks.xy  # (21, 2)
        size = hand_scale(xy)

        # Angles in degrees at middle joint toward base-tip
        angles: Tuple[float, ...] = tuple(
            float(angle_between_vectors(xy[m] - xy[b], xy[t] - xy[m]))
            for (b, m, t) in self.JOINT_TRIPLETS
        )

        # Tip-to-tip distances, normalized
        tips = xy[self.TIP_IDXS]
        tip_dists = []
        for i in range(len(tips)):
            for j in range(i + 1, len(tips)):
                tip_dists.append(float(np.linalg.norm(tips[i] - tips[j])))
        tip_dists_norm = normalize_by_hand_size(tip_dists, size)

        # Finger open/closed heuristic: tip distance to wrist vs size
        wrist = xy[0]
        is_open_bits = []
        for idx in self.TIP_IDXS:
            d = float(np.linalg.norm(xy[idx] - wrist)) / size
            is_open_bits.append(1 if d > 0.6 else 0)

        return FeatureVector(
            angles_deg=angles,
            tip_distances=tip_dists_norm,
            is_open=tuple(is_open_bits),
        )


