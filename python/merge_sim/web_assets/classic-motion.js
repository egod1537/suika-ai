// The C++ engine remains at the original fixed rate. Present a short history
// at the browser clock rate. No prediction, collision detection or scoring
// occurs here, and interpolated values are never sent to the simulation.
export class Motion {
  constructor() {
    this.frames = [];
  }

  reset(state) {
    this.frames = [state];
    this.time = state.total_ticks;
  }

  receive(state) {
    const last = this.frames.at(-1);
    if (!last || state.turn !== last.turn || state.total_ticks < last.total_ticks) {
      this.reset(state);
    } else if (state.total_ticks === last.total_ticks) {
      this.frames[this.frames.length - 1] = state;
    } else {
      this.frames.push(state);
      if (this.frames.length > 8) this.frames.shift();
    }
  }

  step(dt, state) {
    this.time += dt * state.physics_hz;
    return Math.min(Math.ceil(state.physics_hz / 3), Math.max(0, Math.ceil(this.time) - state.total_ticks));
  }

  sample() {
    // Let the asynchronous request for the next pose finish while we draw
    // the previous interval. This also absorbs one missed animation frame.
    const at = this.time - 1.5;
    const frames = this.frames;
    while (frames.length > 1 && frames[1].total_ticks <= at) frames.shift();
    const [a, b] = frames;
    if (!b || at <= a.total_ticks) return a;
    const mix = (at - a.total_ticks) / (b.total_ticks - a.total_ticks);
    const next = new Map(b.objects.map(o => [o.id, o]));
    for (const e of b.eliminating || []) {
      next.set(e.first.id, e.first);
      next.set(e.second.id, e.second);
    }
    const objects = a.objects.map(o => {
      const end = next.get(o.id);
      // A merge replaces two entities. Never slide a parent toward the
      // newly created fruit, even if both are in the same array slot.
      if (!end || end.type !== o.type) return o;
      const angle = end.angle - o.angle;
      return {...o, x: o.x + (end.x - o.x) * mix, y: o.y + (end.y - o.y) * mix,
              angle: o.angle + Math.atan2(Math.sin(angle), Math.cos(angle)) * mix};
    });
    return {...a, total_ticks: at, objects};
  }
}

// A merge removes the parents from simulation immediately. Their last two
// sprites are still visible while the copy of their alpha mask scales up.
export function mergeSprites(view) {
  if (!view.eliminating?.length) return view;
  const hidden = new Set(), fading = [];
  for (const e of view.eliminating) {
    const age = (view.total_ticks - e.tick) / view.physics_hz;
    if (age < 0 || age >= 1 / 15) continue;
    if (!age) hidden.add(e.result);
    const mask = 1 - (1 - age * 15) ** 2;
    fading.push({...e.first, mask}, {...e.second, mask});
  }
  if (!fading.length) return view;
  const objects = view.objects.filter(o => !hidden.has(o.id)).concat(fading);
  objects.sort((a, b) => a.id - b.id);
  return {...view, objects};
}

// NextFruit.Update reads the queue before the player's manual update
// promotes the held fruit. Keep that one presented frame of overlap.
export class NextPanel {
  reset() {
    this.turn = this.tick = this.ready = this.landing = this.landingTime = undefined;
  }

  observe(state, time = state.total_ticks / state.physics_hz) {
    if (this.tick === state.total_ticks && this.turn === state.turn) return this.token;
    const landed = this.turn === state.turn && !this.ready && state.can_drop;
    if (landed) {
      this.landing = state.total_ticks;
      this.landingTime = time;
    }
    this.token = landed ? this.next : state.next_token;
    this.next = state.next_token;
    this.ready = state.can_drop;
    this.tick = state.total_ticks;
    this.turn = state.turn;
    return this.token;
  }

  // PopFromNext queues Fruit.PlayShivering. The six local X tweens
  // affect only the displayed sprite, never the collider or drop position.
  shiver(state, time = state.total_ticks / state.physics_hz) {
    if (!state.show_preview || this.landing == null) return null;
    // DOTween runs in Update and uses elapsed display time, including
    // the fractional remainder of the last physics interval.
    let t = time - this.landingTime;
    // Subtracting two frame timestamps can leave a sub-nanosecond tail.
    if (t <= 0 || t >= 0.30 - 1e-9) return null;
    let x = 0;
    for (const duration of [0.06, 0.05, 0.05, 0.05, 0.04, 0.05]) {
      const u = Math.min(t / duration, 1);
      x += (0.02 - 2 * x) * (2 - u) * u;
      if (t <= duration) break;
      t -= duration;
    }
    return x * Math.SQRT1_2;
  }
}
