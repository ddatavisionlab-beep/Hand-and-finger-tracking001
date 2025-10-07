import numpy as np

from aha.utils.math import angle_between_vectors


def test_angle_between_vectors():
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    ang = angle_between_vectors(a, b)
    assert 89.0 <= ang <= 91.0


