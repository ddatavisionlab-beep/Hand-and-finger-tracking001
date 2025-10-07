import numpy as np

from aha.utils.types import HandLandmarks, HandResult
from aha.vision.finger_features import FingerFeatureExtractor


def fake_result() -> HandResult:
    xy = np.zeros((21, 2), dtype=np.float32)
    # make a simple stretched hand so tips are far
    xy[0] = [0, 0]
    xy[4] = [40, 0]
    xy[8] = [80, 0]
    xy[12] = [120, 0]
    xy[16] = [160, 0]
    xy[20] = [200, 0]
    return HandResult(frame_index=1, landmarks=HandLandmarks(xy=xy), handedness="Right")


def test_feature_vector_lengths():
    fv = FingerFeatureExtractor().extract(fake_result())
    # 5 angles, C(5,2)=10 tip distances, 5 open bits
    assert len(fv.angles_deg) == 5
    assert len(fv.tip_distances) == 10
    assert len(fv.is_open) == 5


