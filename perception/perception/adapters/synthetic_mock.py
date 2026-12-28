"""Original diagnostic shapes, deterministic by episode and tick."""
from dataclasses import asdict
import hashlib
import json
import numpy as np
from PIL import Image, ImageDraw
from ..contracts import Profile, Label, Snapshot, STATES

COLORS = ((239, 90, 73), (70, 174, 165), (246, 193, 76), (141, 119, 217),
          (119, 197, 91), (222, 124, 178), (71, 142, 217), (190, 152, 98))


class SyntheticMockProvider:
    source = "mock"

    def __init__(self, profile=None):
        self.profile = profile or Profile()
        self.config_hash = hashlib.sha256(json.dumps(asdict(self.profile), sort_keys=True).encode()).hexdigest()

    def frame(self, seed, tick):
        p = self.profile
        rng = np.random.default_rng(seed)
        image = Image.new("RGB", p.viewport, (32, 38, 48))
        draw = ImageDraw.Draw(image)
        left, top, right, bottom = p.rect(p.board)
        draw.rectangle((left, top, right-1, bottom-1), fill=(19, 27, 34))
        labels = []
        t = tick/p.hz
        for i in range(seed % 7):
            k = int(rng.integers(p.types))
            radius = .2 + .055*k
            phase, speed = rng.uniform(0, 6.28), rng.uniform(.3, 1.1)
            x = p.width*(.5 + .32*np.sin(phase + speed*t))
            y = p.height*rng.uniform(.14, .83)
            vx = p.width*.32*speed*np.cos(phase + speed*t)
            labels.append(Label(i+1, k, x, y, radius, vx, 0., has_contacted=None))
            u, v = left+(right-left)*x/p.width, bottom-(bottom-top)*y/p.height
            rx, ry = radius*(right-left)/p.width, radius*(bottom-top)/p.height
            draw.ellipse((u-rx, v-ry, u+rx, v+ry), fill=COLORS[k % len(COLORS)])
        current, nxt = seed%p.spawnable, (seed//3)%p.spawnable
        drop = .15 + .7*((seed%11)/10)
        score, state = seed%1000, STATES[seed%3]
        for i, k in enumerate((current, nxt)):
            x, y, r, b = p.rect(p.ui[i])
            u = x+(r-x)*(drop if i == 0 else .5)
            v, s = (y+b)/2, min(b-y, r-x)*.18
            draw.ellipse((u-s, v-s, u+s, v+s), fill=COLORS[k])
        for i, value in ((2, str(score)), (3, state)):
            x, y, _, _ = p.rect(p.ui[i])
            draw.text((x+3, y+3), value, fill="white", font_size=max(10, p.viewport[0]//28))
        ui = dict(current_type=current, next_type=nxt, score=score, gameplay_state=state,
                  drop_x=drop, cooldown_ticks=None, danger_timer_ticks=None)
        return Snapshot(np.array(image), tick, tick, t, f"mock-{seed}", seed, p.profile_id,
                        self.config_hash, "mock-shapes/1", p.image_to_world(), labels, ui)

    def episodes(self, count, frames_per_episode):
        for seed in range(count):
            yield (self.frame(seed, i*4) for i in range(frames_per_episode))
