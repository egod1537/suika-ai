"""Inspect a simulation or JSONL replay in a pygame window."""

import argparse
import colorsys
import math
import os
from pathlib import Path

from . import Simulator
from .replay import ReplayTurn, check_decision, load


def _pygame():
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    return pygame


def _color(token):
    return tuple(round(channel * 255) for channel in colorsys.hsv_to_rgb(token * 0.618034 % 1, 0.47, 0.95))


def _circle(pg, surface, font, center, radius, token, angle=None):
    radius = max(1, radius)
    pg.draw.circle(surface, _color(token), center, radius)
    pg.draw.circle(surface, (32, 40, 58), center, radius, 1)
    if angle is not None:
        tip = (center[0] + math.cos(angle) * radius * 0.83,
               center[1] - math.sin(angle) * radius * 0.83)
        pg.draw.line(surface, (48, 57, 72), center, tip, 1)
    text = font.render(str(token), True, (22, 29, 42))
    surface.blit(text, text.get_rect(center=center))


def _draw(pg, surface, state, font, *, preview=None, collisions=False, velocities=False):
    surface.fill((18, 23, 34))
    width, height = surface.get_size()
    scale = min((width - 2) / state["board_width"], (height - 2) / state["board_height"])
    left = (width - scale * state["board_width"]) / 2
    floor = (height + scale * state["board_height"]) / 2

    def point(x, y):
        return round(left + x * scale), round(floor - y * scale)

    right = state["board_width"]
    top = state["board_height"]
    danger = state["danger_line"]
    pg.draw.line(surface, (155, 167, 192), point(0, 0), point(right, 0))
    pg.draw.line(surface, (155, 167, 192), point(0, 0), point(0, top))
    pg.draw.line(surface, (155, 167, 192), point(right, 0), point(right, top))
    pg.draw.line(surface, (206, 97, 102), point(0, danger), point(right, danger))
    for obj in state["objects"]:
        if not all(map(math.isfinite, (obj["x"], obj["y"], obj["angle"], obj["vx"], obj["vy"]))):
            continue
        token = obj["type"]
        center = point(obj["x"], obj["y"])
        _circle(pg, surface, font, center, round(state["radii"][token] * scale), token, obj["angle"])
        if velocities:
            tip = point(obj["x"] + obj["vx"] * 0.15, obj["y"] + obj["vy"] * 0.15)
            pg.draw.line(surface, (255, 255, 255), center, tip, 2)
    if preview is not None and state["can_drop"]:
        token = state["current_token"]
        center = point(preview, state["drop_height"])
        pg.draw.line(surface, (121, 134, 157), center, point(preview, 0))
        pg.draw.circle(surface, _color(token), center, max(1, round(state["radii"][token] * scale)), 2)
    if collisions:
        for contact in state["contacts"]:
            pg.draw.circle(surface, (255, 234, 143), point(contact["x"], contact["y"]), 3, 1)


def render_rgb(state, width=288, height=400):
    if not 3 <= width <= 8192 or not 3 <= height <= 8192:
        raise ValueError("frame dimensions must be in [3, 8192]")
    pg = _pygame()
    if not pg.font.get_init():
        pg.font.init()
    surface = pg.Surface((width, height))
    font = pg.font.Font(None, max(10, height // 31))
    _draw(pg, surface, state, font)
    return pg.surfarray.array3d(surface).transpose(1, 0, 2).copy()


class Viewer:
    def __init__(self, config, seed, replay_path=None):
        self.config = config
        self.env = Simulator(config, debug_events=True)
        self.seed = seed
        self.env.reset(seed)
        self.action = self.env.schema()["actions"] // 2
        self.rows = None
        self.replay_index = 0
        self.replay_turn = None
        self.paused = False
        self.collisions = False
        self.velocities = False
        self.credit = 0.0
        self.prompt = None
        self.text = ""
        self.message = ""
        if replay_path:
            self.load_replay(replay_path)

    def load_replay(self, path):
        env = Simulator(self.config)
        try:
            seed, rows = load(path, env)
        except ValueError as first_error:
            if "config_hash" not in str(first_error):
                raise
            env = Simulator(self.config, debug_events=True)
            seed, rows = load(path, env)
        env.reset(seed)
        self.env, self.seed, self.rows = env, seed, rows
        self.replay_index = 0
        self.replay_turn = None
        self.paused = True
        self.credit = 0.0
        self.message = f"Replay loaded · {len(rows)} turns"

    def reset(self):
        self.env.reset(self.seed)
        self.replay_index = 0
        self.replay_turn = None
        self.credit = 0.0

    def active(self):
        if self.rows is not None:
            return self.replay_turn is not None and self.replay_turn.active()
        return self.env.decision_active()

    def begin(self):
        if self.active() or self.env.is_finished():
            return
        if self.rows is None:
            self.env.begin_decision(self.action)
        elif self.replay_index < len(self.rows):
            self.replay_turn = ReplayTurn(self.env, self.rows[self.replay_index])
            if not self.replay_turn.active():
                self.finish_replay_turn()

    def finish_replay_turn(self):
        try:
            check_decision(self.env, self.rows[self.replay_index], self.env.last_result())
            self.replay_index += 1
        except ValueError as error:
            self.message = str(error)
            self.paused = True

    def tick(self):
        if not self.active():
            return
        if self.rows is None:
            self.env.tick()
        elif not self.replay_turn.tick():
            self.finish_replay_turn()

    def handle(self, pg, event):
        if event.type == pg.MOUSEMOTION and event.pos[0] < 360:
            self.action = min(self.env.schema()["actions"] - 1,
                              int(event.pos[0] * self.env.schema()["actions"] / 360))
        if event.type != pg.KEYDOWN:
            return
        if self.prompt is not None:
            if event.key == pg.K_ESCAPE:
                self.prompt = None
                pg.key.stop_text_input()
            elif event.key == pg.K_BACKSPACE:
                self.text = self.text[:-1]
            elif event.key == pg.K_RETURN:
                try:
                    if self.prompt == "Seed":
                        seed = int(self.text)
                        if not 0 <= seed < 2**64:
                            raise ValueError("seed must be an unsigned 64-bit integer")
                        self.env = Simulator(self.config, debug_events=True)
                        self.rows = None
                        self.seed = seed
                        self.reset()
                        self.message = f"Seed {seed}"
                    else:
                        self.load_replay(Path(self.text.strip()))
                except (ValueError, RuntimeError, OSError) as error:
                    self.message = str(error)
                self.prompt = None
                pg.key.stop_text_input()
            return
        key = event.key
        if key in {pg.K_LEFT, pg.K_RIGHT}:
            offset = 1 if key == pg.K_RIGHT else -1
            self.action = max(0, min(self.env.schema()["actions"] - 1, self.action + offset))
        elif key == pg.K_SPACE:
            self.begin()
        elif key == pg.K_p:
            self.paused = not self.paused
        elif key == pg.K_PERIOD:
            self.paused = True
            self.begin()
            self.tick()
        elif key == pg.K_RETURN:
            self.paused = True
            self.begin()
            while self.active():
                self.tick()
        elif key == pg.K_r:
            self.reset()
        elif key == pg.K_c:
            self.collisions = not self.collisions
        elif key == pg.K_v:
            self.velocities = not self.velocities
        elif key in {pg.K_s, pg.K_l}:
            self.prompt = "Seed" if key == pg.K_s else "Replay path"
            self.text = ""
            pg.key.start_text_input()

    def update(self, elapsed):
        if self.paused or self.prompt is not None:
            self.credit = 0.0
            return
        if self.rows is not None:
            self.begin()
        self.credit += min(elapsed, 0.1) * self.env.physics_hz
        ticks = int(self.credit)
        self.credit -= ticks
        for _ in range(ticks):
            self.tick()

    def draw(self, pg, surface, font):
        state = self.env.render_state()
        surface.fill((25, 32, 47))
        board = surface.subsurface((0, 0, 360, surface.get_height()))
        preview = self.env.action_position(self.action)
        if self.rows is not None and self.replay_index < len(self.rows):
            row = self.rows[self.replay_index]
            preview = row.get("position", self.env.action_position(row["action"]))
        _draw(pg, board, state, font, preview=preview,
              collisions=self.collisions, velocities=self.velocities)

        def label(text, x, y, color=(224, 231, 245)):
            image = font.render(str(text), True, color)
            surface.blit(image, (x, y))

        label(f"Score {state['score']}    Turn {state['turn']}", 380, 22)
        status = state["termination_reason"] or ("Paused" if self.paused else "Running")
        label(status.replace("_", " "), 380, 49)
        label("Current", 381, 85)
        label("Next", 481, 85)
        _circle(pg, surface, font, (411, 130), 18, state["current_token"])
        _circle(pg, surface, font, (497, 130), 18, state["next_token"])
        lines = [
            "Mouse / arrows   Move drop",
            "Space   Drop",
            "P   Pause / resume",
            ".   Advance one physics tick",
            "Enter   Finish one decision",
            "R   Reset     S   Change seed",
            "C   Contacts     V   Velocities",
            "L   Load replay",
        ]
        for i, line in enumerate(lines):
            label(line, 380, 177 + i * 25, (176, 190, 214))
        if self.prompt is not None:
            label(self.prompt, 380, 400)
            label(self.text[-30:], 380, 428)
        elif self.message:
            label(self.message[:34], 380, 410)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    pg = _pygame()
    pg.display.init()
    pg.font.init()
    try:
        surface = pg.display.set_mode((660, 500))
        pg.display.set_caption("Merge Simulator")
        clock = pg.time.Clock()
        font = pg.font.Font(None, 22)
        viewer = Viewer(args.config, args.seed, args.replay)
        running = True
        while running:
            elapsed = clock.tick(60) / 1000
            for event in pg.event.get():
                if event.type == pg.QUIT:
                    running = False
                elif event.type == pg.TEXTINPUT and viewer.prompt is not None:
                    viewer.text += event.text
                else:
                    viewer.handle(pg, event)
            viewer.update(elapsed)
            viewer.draw(pg, surface, font)
            pg.display.flip()
    finally:
        pg.quit()


if __name__ == "__main__":
    main()
