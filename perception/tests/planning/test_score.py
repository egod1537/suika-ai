import numpy as np
import pytest

from perception.inference.web_score import DIMS, ScoreReader, features


def test_score_reader_segments_and_refuses_unknown():
    image = np.zeros((64, 192, 3), np.uint8)
    assert features(image) is None
    image[20:45, 74:91] = 255
    image[20:45, 98:114] = 255
    image[24:41, 102:110] = 0
    x = features(image)
    assert x.shape == (2, DIMS) and np.isfinite(x).all()
    assert ScoreReader(np.zeros((DIMS, 10)))(image)[0] is None
    with pytest.raises(ValueError):
        ScoreReader(np.zeros((DIMS, 11)))
    with pytest.raises(ValueError):
        ScoreReader(np.full((DIMS, 10), np.inf))
    assert features(np.full_like(image, 255)) is None
