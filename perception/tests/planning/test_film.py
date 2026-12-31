import pytest

from planning.film import FPS, SPEED, tick_stride


def test_real_ticks_sampled_at_playback_rate():
    assert tick_stride(120) == 12
    assert FPS * tick_stride(120) == SPEED * 120
    assert tick_stride(120, 60, 1) == 2
    with pytest.raises(ValueError):
        tick_stride(100, 30, 1)
