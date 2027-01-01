"""Read only pinned, complete, on-policy training games for the high-tier camera supplement."""

import json
from contextlib import closing

from perception.data.dataset import WindowDataset
from perception.data.provider_simulator import episode_seed
from perception.data.rare import replay_tasks
from planning.state import seed_for

from .contracts import digest_obj
from .holdout import parent
from .store import Store
from .worker import read


def extract_game(record, q, ref, config_hash):
    identity = record["identity"]
    spec = identity["spec"]
    if (
        record["format"] != "ppo-training-games-v1"
        or record["source"] != "on-policy"
        or record["action_mode"] != "sample"
        or record["job"] != q.job_id
        or q.job_type != "rl_train"
        or q.dataset_id is not None
        or q.checkpoint_id is not None
        or identity["configuration"] != q.config_hash
        or identity["git"] != q.git_commit
        or identity["seed"] != q.seed
        or identity["algorithm"] != "ppo"
        or spec["config_hash"] != config_hash
        or spec["actions"] != 512
        or spec["hold_ticks"] != 16
        or spec.get("wait_ticks")
        or ref["selection"] not in ("first_top", "best_top")
    ):
        raise ValueError("expected an ordinary fixed-drop PPO game")
    row = record["games"][ref["selection"]].copy()
    sha = row.pop("sha256")
    acts = row["actions"]
    if (
        sha != ref["trajectory"]
        or sha != digest_obj(row)
        or row["top_tier"] is not True
        or not isinstance(acts, list)
        or not 1 <= len(acts) <= 2000
        or any(type(a) is not int or not 0 <= a < 512 for a in acts)
        or len(acts) != row["last_step"] - row["first_step"] + 1
        or row["last_policy_version"] < row["first_policy_version"]
    ):
        raise ValueError("invalid serialized training game")
    return dict(
        seed=row["seed"],
        score=row["score"],
        actions=acts,
        source=ref["hash"],
        trajectory=sha,
        split=ref["split"],
    )


def histories(c):
    from planning.rollout import spec_for

    s = c.options["study"]
    e = s["experiment"]
    ds = WindowDataset(c.input("dataset").parent, "train", [128, 192])
    if ds.hash != e["base"]:
        raise ValueError("unexpected original observations")
    protected = {
        json.loads(row)["seed"]
        for row in ds.checked("episodes.jsonl").read_text().splitlines()
    }
    for root, n in e["independent_camera"]:
        protected.update(episode_seed(root, i) for i in range(n))
    for split in ("val", "test_locked", "stress", "teacher"):
        protected.update(
            seed_for("nm-game", split, s["seeds"][split], i) for i in range(100)
        )
    expected = spec_for("surface")
    results = []
    with closing(Store(readonly=True)) as db:
        for ref in e["sources"]:
            path, job = parent(db, ref["id"], "training-games", ref["hash"])
            q = db.request(job)
            game = extract_game(read(path), q, ref, expected.config_hash)
            if game["seed"] in protected or q.seed not in s["seeds"]["train"]:
                raise ValueError("overlap or wrong training seed")
            protected.add(game["seed"])
            results.append(game)
    replay_tasks(
        [{k: r[k] for k in ("source", "seed", "trajectory", "split")} for r in results],
        e["per"],
        c.options["windows"],
    )
    return results
