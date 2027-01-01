import pytest

from scripts.mac_pressure_report import check_samples, check_stop


def test_warning_review_needs_a_recent_clean_minute():
    def sample(at, pressure="normal", swap=100):
        return at, dict(pressure=dict(value=pressure), swap=dict(value=swap))

    good = [sample(i) for i in range(0, 90, 2)]
    assert check_samples(good, 90) == 100
    for bad in (
        good[-3:],
        good[:12] + good[20:],
        good + [sample(90, swap=105)],
        good + [sample(90, "warning")],
        good + [sample(90, "unknown")],
    ):
        with pytest.raises(ValueError):
            check_samples(bad, 90)
    with pytest.raises(ValueError):
        check_samples(good, 120)


def test_review_never_treats_a_crash_or_critical_event_as_a_warning():
    record = dict(
        reason="warning_pressure",
        limit="warning_pressure",
        at=42.0,
        exit_code=0,
        killed=False,
        preflight=False,
    )
    check_stop(record)
    for changes in (
        dict(reason="critical_pressure"),
        dict(limit="oom"),
        dict(killed=True),
        dict(exit_code=1),
        dict(preflight=True),
        dict(at=float("nan")),
    ):
        with pytest.raises(ValueError):
            check_stop(record | changes)
