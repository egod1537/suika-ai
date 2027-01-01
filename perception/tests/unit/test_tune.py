import pytest

from perception.training.tune import choose


def test_prefer_small_safe_settings():
    base = dict(workers=0, batch=4, safe=True, samples_s=50.0, val_loss=1.0)
    assert choose([base, base | dict(batch=8, samples_s=52.0)]) == base
    faster = base | dict(batch=8, samples_s=54.0)
    assert choose([faster, base]) == faster
    assert choose([base, base | dict(batch=16, samples_s=60.0, val_loss=2.0)]) == base
    with pytest.raises(RuntimeError):
        choose([base | dict(safe=False)])
