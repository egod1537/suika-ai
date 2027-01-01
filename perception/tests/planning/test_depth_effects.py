import pytest

from perception.data.schemas import digest
from planning.grid41.depth_effects import MAC_MODES, group, summarize
from planning.grid41.design import PUBLIC, read
from planning.grid41.release_fit import rows


def panel():
    for s in range(895200, 895328):
        for k in MAC_MODES:
            extra = 2 if k == "third64" else 0
            yield {
                "seed": s,
                "parent": 0,
                "tag": k,
                "calls": 2000,
                "drops": 170 + extra,
                "score": 1000 + extra,
                "watermelon": 0,
                "clears": 0,
                "live_mass": 1023 if not extra else 1031,
                "total_mass": 1027 if not extra else 1035,
                "W_drop": 170,
                "W_live": int(extra > 0),
                "WM_drop": 0,
                "WM_live": 0,
                "WW_drop": 0,
                "WW_live": 0,
            }


def test_inclusive_crossing_and_cost():
    data = list(panel())
    blocks = group(data, "policy")
    for k in MAC_MODES:
        assert (blocks[k]["before_W"] == 170).all()
        assert (blocks[k]["after_W"] == (2 if k == "third64" else 0)).all()
    with pytest.raises(ValueError, match="incomplete"):
        group(data[:-1], "policy")
    with pytest.raises(ValueError, match="prefix"):
        group([data[0] | {"W_drop": 169}, *data[1:]], "policy")
    with pytest.raises(ValueError, match="duplicate"):
        group(data + [data[-1]], "policy")


@pytest.mark.parametrize("mode", ["policy", "grid41"])
def test_secondary_reports(mode):
    f = PUBLIC / f"depth-{mode}.json"
    if f.is_file():
        summary = read(f)
        assert summary["rows_sha256"] == digest(f.with_suffix(".csv"))
        for key, value in summarize(rows(f.with_suffix(".csv")), mode).items():
            assert summary[key] == value
    elif mode == "policy":
        d = summarize(list(panel()), mode)["effects"]
        assert d["third64-short34"]["after_W"]["delta"] == 2
        assert d["third64-short34"]["before_W"]["ci"] == [0, 0]
        assert d["interval_next"]["score"]["delta"] == 0
