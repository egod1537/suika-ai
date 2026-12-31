"""Browser commands and replay state for one simulation session."""

import json
import math
from http import HTTPStatus

from . import Simulator
from .replay import Playback, _header, decision_row, parse

PREVIEW_DELAY_SECONDS = 0.30


class ClientError(ValueError):
    def __init__(self, message, status=HTTPStatus.BAD_REQUEST):
        super().__init__(message)
        self.status = status


def read_seed(value):
    if not isinstance(value, str) or not (1 <= len(value) <= 20 and value.isascii() and value.isdecimal()):
        raise ClientError("시드는 0 이상인 정수여야 합니다.")
    seed = int(value)
    if seed >= 2**64:
        raise ClientError("시드는 18446744073709551615 이하여야 합니다.")
    return seed


def replay_view(playback):
    row = playback.next_row() or {}
    view = {
        "index": playback.index,
        "total": len(playback.rows),
        "next_action": row.get("action"),
        "error": playback.divergence,
    }
    if "position" in row:
        view["next_position"] = row["position"]
    return view


class WebSession:
    def __init__(self, config, seed, opening_sequence=None):
        self.config = config
        if opening_sequence is None:
            opening_sequence = []
        if (not isinstance(opening_sequence, list) or len(opening_sequence) > 10000 or
                any(type(token) is not int or token < 0 or token >= 11 for token in opening_sequence)):
            raise ClientError("opening_sequence은 0~10 사이 정수 배열이어야 합니다.")
        self.opening_sequence = tuple(opening_sequence)
        self.env = self._new_env()
        self.render_profile = "steam_classic" if self.env.is_classic else "web"
        self.seed = seed
        self.best_score = 0
        self.playback = None
        self.recording = []
        self.rewind()
        radii = self.env.render_state()["radii"]
        spawn_radii = radii[:self.env.schema()["spawnable_types"]]
        spawn_radii.extend(radii[token] for token in self.opening_sequence)
        self.max_spawn_radius = max(spawn_radii)

    def _new_env(self, *, debug_events=True):
        env = Simulator(self.config, debug_events=debug_events)
        if self.opening_sequence:
            env.set_public_opening_tokens(list(self.opening_sequence))
        return env

    def reset(self, seed):
        if self.playback is not None:
            self.env = self._new_env()
        self.playback = None
        self.seed = seed
        self.rewind()

    def rewind(self):
        self.env.reset(self.seed)
        self.player_x = self.env.render_state()["board_width"] / 2
        self.recording.clear()
        self.action = None
        self.positioned = False
        if self.playback is not None:
            self.playback.rewind()

    def load(self, text):
        env = self._new_env()
        lines = text.removeprefix("\ufeff").splitlines()
        try:
            seed, rows = parse(lines, env)
        except ValueError as error:
            if str(error) != "incompatible replay config_hash":
                raise
            # Native recordings normally use the config's debug setting.
            env = self._new_env(debug_events=None)
            seed, rows = parse(lines, env)
        self.env, self.seed = env, seed
        self.playback = Playback(env, rows)
        self.rewind()

    def active(self):
        return self.env.decision_active() if self.playback is None else self.playback.active()

    def recorded_turn(self):
        return decision_row(self.env, self.action, self.env.last_result(), positioned=self.positioned)

    def begin(self, action, position=None):
        if self.playback is not None:
            if not self.playback.has_next():
                raise ClientError("리플레이 재생이 끝났습니다.")
            if self.playback.active():
                raise ClientError("리플레이 재생 중입니다.")
            self.playback.begin()
            return
        if type(action) is not int or not 0 <= action < self.env.schema()["actions"]:
            raise ClientError("투하 위치가 범위를 벗어났습니다.")
        if not self.env.can_drop():
            raise ClientError("다음 과일을 아직 투하할 수 없습니다.")
        # A live drop may be followed by either a pointer or a discrete action.
        # Save the previous turn only once the new drop succeeds.
        previous = self.recorded_turn() if self.env.decision_active() else None
        if position is None:
            self.env.begin_decision(action)
        else:
            if type(position) not in (int, float) or not math.isfinite(position):
                raise ClientError("투하 위치가 올바르지 않습니다.")
            self.env.begin_desktop_decision_at_position(action, float(position))
        if previous is not None:
            self.recording.append(previous)
        self.action = action
        self.positioned = position is not None
        if self.env.is_classic:
            self.player_x = self.env.render_state()["drop_x"]
        if not self.env.decision_active():
            self.recording.append(self.recorded_turn())

    def _after_advance(self):
        self.best_score = max(self.best_score, self.env.score)
        if self.playback is None and not self.env.decision_active():
            self.recording.append(self.recorded_turn())

    def advance(self, count):
        if not self.active():
            return
        source = self.env if self.playback is None else self.playback
        for _ in range(count):
            if not source.tick():
                break
        self._after_advance()

    def step(self, action):
        if not self.active():
            self.begin(action)
        # Live Classic physics continues while aiming. A replay instead
        # runs to the recorded tick even if the next drop is already legal.
        while self.active():
            if self.playback is None and self.env.is_classic and self.env.can_drop():
                break
            self.advance(1)

    def frame(self, data):
        count = data.get("ticks")
        if (not self.env.is_classic or self.playback is not None or not self.positioned or not self.active()
                or type(count) is not int or not 1 <= count <= (self.env.physics_hz + 2) // 3):
            raise ClientError("잘못된 클래식 프레임입니다.")
        self.move_player(data, count)
        self.env.advance_frame(count)
        self._after_advance()

    def move_player(self, data, ticks):
        if self.playback is not None or not self.env.is_classic:
            raise ClientError("클래식 플레이 중에만 이동할 수 있습니다.")
        axis = data.get("axis", 0)
        x = data.get("aim", self.player_x)
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in (x, axis)):
            raise ClientError("플레이어 위치가 올바르지 않습니다.")
        self.player_x = self.env.player_position(x, axis, ticks / self.env.physics_hz)

    def export(self):
        rows = self.recording[:]
        if self.playback is None and self.positioned and self.active():
            rows.append(self.recorded_turn())
        if not rows:
            raise ClientError("저장할 결정이 없습니다.")
        lines = [_header(self.env, self.seed), *rows]
        return "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in lines)

    def state(self):
        view = self.env.frame_state()
        # An invalid physics state can still be displayed using the valid bodies.
        view["objects"] = [
            obj for obj in view["objects"]
            if all(math.isfinite(obj[key]) for key in ("x", "y", "vx", "vy", "angle"))
        ]
        view["contacts"] = [
            contact for contact in view["contacts"][-40:]
            if math.isfinite(contact["x"]) and math.isfinite(contact["y"])
        ]
        active = self.active()
        actions = self.env.schema()["actions"]
        if self.playback is not None:
            view["can_drop"] = not active and not self.env.is_finished() and self.playback.has_next()
        return {
            **view,
            # The aiming fruit is visual only. The engine still owns input eligibility.
            "show_preview": view["can_drop"] or (
                not self.env.is_classic and self.playback is None and active and not self.env.is_finished()
                and view["physics_ticks"] >= math.ceil(PREVIEW_DELAY_SECONDS * self.env.physics_hz)
            ),
            "score": str(view["score"]),
            "reward": str(view["reward"]),
            "seed": str(self.seed),
            "action_bins": actions,
            "max_spawn_radius": self.max_spawn_radius,
            "min_x": self.env.action_position(0),
            "max_x": self.env.action_position(actions - 1),
            "player_x": self.player_x,
            "engine": self.env.engine,
            "active": active,
            "physics_hz": self.env.physics_hz,
            "recorded": len(self.recording),
            "replay": replay_view(self.playback) if self.playback is not None else None,
            "render_profile": self.render_profile,
            "best_score": str(self.best_score),
            "screen_state": ("game_over" if view["termination_reason"] else
                             "falling" if active and not view["can_drop"] else "playing"),
        }

    def command(self, data):
        operation = data.get("command")
        if operation == "export":
            return {"text": self.export()}
        if operation == "reset":
            self.reset(read_seed(data.get("seed")))
        elif operation == "rewind":
            self.rewind()
        elif operation == "load":
            text = data.get("text")
            if not isinstance(text, str):
                raise ClientError("JSONL 리플레이를 선택하세요.")
            self.load(text)
        elif operation == "aim":
            self.move_player(data, 0)
        elif operation == "drop":
            self.begin(data.get("action"), data.get("position"))
        elif operation == "tick":
            if not self.active():
                self.begin(data.get("action"))
            self.advance(1)
        elif operation == "step":
            self.step(data.get("action"))
        elif operation == "frame":
            self.frame(data)
        elif operation == "advance":
            count = data.get("ticks")
            if type(count) is not int or not 1 <= count <= 32:
                raise ClientError("한 요청에서 1~32틱을 실행할 수 있습니다.")
            if "aim" in data or "axis" in data:
                self.move_player(data, count)
            self.advance(count)
        else:
            raise ClientError("알 수 없는 명령입니다.")
        return self.state()
