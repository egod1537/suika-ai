from types import SimpleNamespace

import numpy as np
import pytest

from planning.web_closed import copy_pixels, window


def test_web_transfer_preserves_all_channels():
    rgba = np.random.default_rng(921).integers(0, 256, (57, 34, 4), dtype=np.uint8)
    target = np.empty((*rgba.shape[:2], 3), dtype=np.uint8)
    copy_pixels(target, rgba[:, :, :3])
    np.testing.assert_array_equal(target, rgba[:, :, :3])
    with pytest.raises(ValueError):
        copy_pixels(target, rgba)


def test_first_clock_is_real_and_frozen_world_does_not_advance(monkeypatch):
    from planning import web_closed

    client = SimpleNamespace(pixels=np.zeros((4, 5, 5, 3), np.uint8))
    seen = []
    view = SimpleNamespace(
        present=lambda dt: seen.append(dt),
        public_rgb=lambda: np.full((5, 5, 3), 17, np.uint8),
    )
    stamps = iter([0.1, 0.101, 0.119, 0.130, 0.144] * 2)
    monkeypatch.setattr(
        web_closed, "time", SimpleNamespace(perf_counter=lambda: next(stamps))
    )
    values, latest, start = window(client, view, 0, advance=False)
    assert (latest, start) == (0.144, 0.1) and not seen
    assert [v for v, _ in values] == pytest.approx([0.001, 0.019, 0.03, 0.044])
    active, _, _ = window(client, view, 100, advance=True)
    assert seen == [2, 2, 2]
    assert [t for t, _ in active] == pytest.approx([2, 2.04, 2.08, 2.12])
    assert np.all(client.pixels == 17)
