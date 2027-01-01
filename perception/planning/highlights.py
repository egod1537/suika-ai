"""A bounded private record of games completed during stochastic PPO training."""

from copy import deepcopy

from experiment_runtime.contracts import digest_obj
from perception.data.schemas import write_json


class TrainingGames:
    """Preserve a complete drop history even if the game spans policy updates."""

    def __init__(self):
        self.turn = 0  # Number of actions taken by each vector slot.
        self.selected = {}

    def state(self):
        return dict(turn=self.turn, selected=deepcopy(self.selected))

    def restore(self, state):
        self.turn = state["turn"]
        self.selected = deepcopy(state["selected"])

    def finish(self, slot, episode, seed, actions, score, top):
        keep = []
        if "peak" not in self.selected or score > self.selected["peak"]["score"]:
            keep.append("peak")
        if top:
            if "first_top" not in self.selected:
                keep.append("first_top")
            if (
                "best_top" not in self.selected
                or score > self.selected["best_top"]["score"]
            ):
                keep.append("best_top")
        if not keep:
            return
        row = dict(
            slot=slot,
            episode_index=episode,
            seed=seed,
            first_step=self.turn - len(actions) + 1,
            last_step=self.turn,
            actions=actions.copy(),
            score=score,
            top_tier=top,
        )
        for kind in keep:
            self.selected[kind] = row

    def export(self, c, identity, horizon, counters, *, version_ends=()):
        from bisect import bisect_left

        if self.turn * c.options["envs"] != counters["decisions"]:
            raise ValueError("training game step count")
        if self.selected.get("peak", {}).get("score") != counters[
            "training_peak"
        ] or bool(counters["top_tier_games"]) != ("best_top" in self.selected):
            raise ValueError("training game outcome mismatch")
        games = {}
        for kind, row in self.selected.items():
            start, end = row["first_step"], row["last_step"]
            if (
                not 1 <= start <= end <= self.turn
                or len(row["actions"]) != end - start + 1
                or any(
                    a not in range(identity["spec"]["actions"]) for a in row["actions"]
                )
            ):
                raise ValueError("incomplete training game")
            # A trajectory can straddle a rollout boundary. The exported best
            # actor is unrelated to these sampled historical action choices.
            item = row | dict(
                first_policy_version=bisect_left(version_ends, start)
                if version_ends
                else (start - 1) // horizon,
                last_policy_version=bisect_left(version_ends, end)
                if version_ends
                else (end - 1) // horizon,
            )
            games[kind] = item | dict(sha256=digest_obj(item))
        file = "training-games.json"
        write_json(
            c.path / file,
            dict(
                format="ppo-training-games-v1",
                job=c.req.job_id,
                identity=identity,
                source="on-policy",
                action_mode="sample",
                horizon=horizon,
                games=games,
            ),
        )
        c.output("training-games", file)
