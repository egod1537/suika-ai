import {loadClassic} from "./classic-assets.js";
import {ClassicRenderer} from "./classic-render.js";
import {Motion, NextPanel, mergeSprites} from "./classic-motion.js";
import {CommandQueue, request, transport} from "./classic-transport.js";
import {dialogs, localScores, resultArrows, resultRanks} from "./classic-dialog.js";

const query = new URLSearchParams(location.search);
const manual = query.has("manual");
// Match the isolated reference device across client operating systems.
const profile = query.get("profile") === "windows" ? "windows" : "mesa";
const desk = document.querySelector("#board");
const playfield = document.querySelector("#playfield");
const loading = document.querySelector("#loading"), menu = document.querySelector("#menu");
const choices = document.querySelector("#choices");
const status = document.querySelector("#status");
const held = new Set();
const sounds = new Set();
const motion = new Motion();
const nextPanel = new NextPanel();
const storage = "merge-sim.classic.";
const clock = () => performance.now() / 1000;
const newSeed = () => String(crypto.getRandomValues(new Uint32Array(1))[0]);
let commands, state, renderer, introLength, last, elapsed = 0;
let dropQueued = false, advancing = false, endedAt = null, mute = query.has("mute") || manual;
let revision = 0, music, gesture = false, running = true;
let touchAim = null;
let stored = [];
const ui = {time: 0, realtime: !manual, page: 0, previous: [], x: 3.104, best: 0, sad: new Set(),
            intro: false};

function preferences() {
  try {
    stored = JSON.parse(localStorage.getItem(storage + "scores") || "[]")
      .filter(r => Number.isInteger(r.score) && r.score >= 0 && typeof r.day === "string");
    mute ||= localStorage.getItem(storage + "mute") === "1";
  } catch { stored = []; }
}

function chart() {
  const today = new Date().toLocaleDateString("sv-SE");
  ui.previous = localScores(stored, today, ui.page);
  ui.best = stored.reduce((best, row) => Math.max(best, row.score), 0);
}

function recordResult() {
  const day = new Date().toLocaleDateString("sv-SE");
  ui.result = resultRanks(stored, day, +state.score);
  ui.lastBoard = {page: ui.page, previous: ui.previous, best: ui.best};
  if (manual || query.has("opening_sequence")) return;
  stored.push({day, score: +state.score});
  try { localStorage.setItem(storage + "scores", JSON.stringify(stored)); } catch {}
}

function play(name) {
  if (mute || document.hidden || !gesture || manual) return;
  const sound = new Audio("/classic/" + name + ".ogg");
  sound.volume = 0.36;
  sounds.add(sound);
  const release = () => sounds.delete(sound);
  sound.addEventListener("ended", release, {once: true});
  sound.play().catch(release);
}

function unlockAudio() {
  if (manual) return;
  gesture = true;
  if (mute || document.hidden) {
    for (const sound of sounds) sound.pause();
    sounds.clear();
  }
  if (mute || document.hidden || endedAt !== null) {
    music?.pause();
  } else {
    if (!music) {
      music = new Audio("/classic/bgm.ogg");
      music.loop = true;
    }
    music.volume = menu.hidden ? 0.22 : 0.085;
    if (music.paused) music.play().catch(() => {});
  }
}

function toggleMute() {
  mute = !mute;
  try { localStorage.setItem(storage + "mute", mute ? "1" : "0"); } catch {}
  unlockAudio();
  status.textContent = mute ? "소리 꺼짐" : "소리 켜짐";
}

function resize() {
  const limit = manual || query.has("native") ? 3840 : 1920;
  const width = Math.max(320, Math.min(limit, Math.round(desk.getBoundingClientRect().width * devicePixelRatio / 16) * 16));
  for (const canvas of [desk, playfield]) {
    if (width === canvas.width) continue;
    canvas.width = width;
    canvas.height = width * 9 / 16;
  }
}

function presented() {
  return manual || !state.active || state.termination_reason ? state : motion.sample();
}

function draw() {
  if (!renderer || !state) return;
  const view = presented();
  const next = nextPanel.observe(view, ui.time);
  ui.shiver = nextPanel.shiver(view, ui.time);
  const sprites = mergeSprites(view);
  renderer.draw(next === view.next_token ? sprites : {...sprites, next_token: next}, ui);
  Object.assign(document.body.dataset, {
    simTurn: view.turn, simActive: view.active, simCurrent: view.current_token ?? "",
    simNext: view.next_token ?? "", simScore: view.score, simTicks: state.total_ticks,
    renderTick: view.total_ticks, simReady: view.can_drop, simAim: ui.x, simEngine: view.engine, profile,
    raster: renderer.gpu ? "webgl" : "canvas", chartPage: ui.page, muted: mute,
    screenState: ui.intro ? "ready" : ui.dialog === "title" ? "title" :
                 (!menu.hidden && endedAt === null) ? "paused" : view.screen_state
  });
}

function fail(error) {
  running = false;
  music?.pause();
  loading.hidden = false;
  loading.textContent = error.message;
  console.error(error);
}

async function command(data) {
  const serial = revision;
  const next = await commands.submit(data);
  if (data.command === "export") return next.text;
  applyState(data, next, serial);
  return next;
}

function applyState(data, next, serial) {
  if (serial === revision && (data.command === "aim" || data.axis || data.command === "reset")) {
    ui.x = next.player_x;
  }
  if (data.command === "drop") play("drop");
  for (const effect of next.merge_effects) {
    if (effect.tick <= state.total_ticks) continue;
    play(effect.level >= 9 ? "watermelonMerge" : "merge");
  }
  if (next.score !== state.score || next.can_drop !== state.can_drop) {
    status.textContent = next.score + "점" + (next.can_drop ? ", 떨어뜨릴 수 있습니다." : "");
  }
  state = next;
  if (!manual) motion.receive(next);
  if (state.termination_reason && endedAt === null) {
    endedAt = ui.time;
    recordResult();
    music?.pause();
    play("game_over");
    play("game_over_wow");
  }
}

function changePage(dir) {
  // This offline port keeps the three local score periods in this browser.
  ui.page = (ui.page + 3 + dir) % 3;
  preferences();
  chart();
  play("select");
  draw();
}

function showMenu(kind = endedAt === null ? "pause" : "result") {
  touchAim = null;
  const finished = kind === "result";
  menu.hidden = false;
  held.clear();
  ui.dialog = kind;
  ui.selected = kind === "quit" || kind === "retry" ? 1 : 0;
  if (finished) {
    ui.page = 0;
    chart();
  }
  const result = document.querySelector("#result");
  result.hidden = !finished;
  result.textContent = state.score + "점";
  const {title, buttons} = dialogs[kind];
  document.querySelector("#menu-heading").textContent = title;
  const toTitle = () => showMenu("title");
  const actions = {
    pause: [resume, () => showMenu("retry"), () => showMenu("quit")],
    retry: [restart, () => showMenu("pause")],
    quit: [toTitle, () => showMenu("pause")],
    title: [restart],
    result: [restart, () => changePage(1), toTitle]
  };
  choices.replaceChildren();
  for (const [i, {label, x, y, w, h}] of buttons.entries()) {
    const button = document.createElement("button");
    button.textContent = label;
    button.style.left = (x - w / 2) / 19.2 + "%";
    button.style.top = (y - h / 2) / 10.8 + "%";
    button.style.width = w / 19.2 + "%";
    button.style.height = h / 10.8 + "%";
    button.addEventListener("focus", () => {
      if (ui.selected === i) return;
      ui.selected = i;
      play("select");
      draw();
    });
    button.addEventListener("pointermove", () => button.focus());
    button.addEventListener("click", () => {
      play("click");
      Promise.resolve(actions[kind][i]()).catch(fail);
    });
    choices.append(button);
  }
  choices.children[ui.selected].focus();
  if (gesture) unlockAudio();
  draw();
}

function resume() {
  if (endedAt !== null) return;
  ui.dialog = null;
  menu.hidden = true;
  desk.focus({preventScroll: true});
  last = clock();
  if (gesture) unlockAudio();
  draw();
}

function initRound() {
  ui.intro = !manual && !query.has("opening_sequence") && !query.has("skip_intro");
  ui.introTime = null;
  ui.time = 0;
  ui.x = state.player_x;
  ui.page = 0;
  ui.result = ui.lastBoard = null;
  touchAim = null;
  nextPanel.reset();
  ui.sad.clear();
  motion.reset(state);
  revision++;
  chart();
  last = clock();
  elapsed = 0;
  endedAt = null;
  held.clear();
  resume();
}

async function restart() {
  if (dropQueued) return;
  dropQueued = true;
  try {
    await command({command: "reset", seed: query.get("seed") || newSeed()});
    initRound();
  } finally { dropQueued = false; }
}

function isPlaying() {
  return running && state && !ui.intro && menu.hidden && endedAt === null;
}

async function drop() {
  if (!isPlaying() || !state.can_drop || !presented().can_drop || dropQueued) return;
  dropQueued = true;
  const position = ui.x;
  const action = Math.round((position - state.min_x) * (state.action_bins - 1) / (state.max_x - state.min_x));
  try {
    await command({command: "drop", action, position});
    elapsed = 0;
    draw();
  } finally { dropQueued = false; }
}

function pointer(event) {
  if (!event.isPrimary) return null;
  const rect = desk.getBoundingClientRect();
  const x = (event.clientX - rect.left) * 1920 / rect.width;
  const y = (event.clientY - rect.top) * 1080 / rect.height;
  if (!isPlaying()) return null;
  // Use a local preview between server frames. Drop positions and controller
  // movement are always validated by Simulator in the C++ engine.
  const aim = 3.104 + (x - 960) / 108;
  const margin = 64 * 1920 / rect.width / 108;
  ui.x = Math.min(state.max_x, Math.max(state.min_x, aim));
  revision++;
  if (manual) draw();
  return {x, y, inside: aim >= state.min_x - margin && aim <= state.max_x + margin};
}

function bindInputs() {
  menu.addEventListener("click", event => {
    if (event.target !== menu || ui.dialog !== "result") return;
    const rect = menu.getBoundingClientRect();
    const x = (event.clientX - rect.left) * 1920 / rect.width;
    const y = (event.clientY - rect.top) * 1080 / rect.height;
    const arrow = resultArrows.find(a => Math.abs(a.x - x) < 36 && Math.abs(a.y - y) < 36);
    if (arrow) changePage(arrow.direction);
  });
  desk.addEventListener("pointermove", pointer);
  desk.addEventListener("pointerdown", e => {
    if (e.button !== 0 || !e.isPrimary) return;
    unlockAudio();
    if (ui.intro) { ui.intro = false; draw(); return; }
    const p = pointer(e);
    if (!p) return;
    if (p.y > 1025 && p.x > 1800) showMenu();
    else if (p.y > 489 && p.y < 592 && p.x < 565) changePage(p.x < 302 ? -1 : 1);
    else if (p.inside && e.pointerType === "mouse") drop().catch(fail);
    else if (p.inside) {
      touchAim = e.pointerId;
      desk.setPointerCapture(e.pointerId);
    }
  });
  desk.addEventListener("pointerup", e => {
    // Touchscreens implicitly capture even the tap that skips the intro.
    // Only release a fruit if this pointer started a drag on a playable board.
    if (touchAim !== e.pointerId) return;
    touchAim = null;
    if (pointer(e)?.inside) drop().catch(fail);
  });
  desk.addEventListener("lostpointercapture", e => {
    if (touchAim === e.pointerId) touchAim = null;
  });
  window.addEventListener("keydown", e => {
    if (e.ctrlKey || e.altKey || e.metaKey) return;
    const k = e.code;
    if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "KeyA", "KeyD", "KeyZ", "Space",
           "Enter", "KeyP", "KeyV", "Escape", "KeyQ", "KeyE", "KeyC", "KeyR", "KeyM"].includes(k)) return;
    e.preventDefault();
    if (e.repeat) return;
    unlockAudio();
    if (k === "KeyM") { toggleMute(); return; }
    if (ui.intro) { ui.intro = false; draw(); return; }
    if (k === "KeyR") { restart().catch(fail); return; }
    if (k === "KeyV" || k === "KeyP" || k === "Escape") {
      if (ui.dialog === "quit" || ui.dialog === "retry") showMenu("pause");
      else if (endedAt === null && ui.dialog !== "title") menu.hidden ? showMenu() : resume();
      return;
    }
    if (!menu.hidden) {
      const buttons = [...choices.children], i = buttons.indexOf(document.activeElement);
      if (["KeyZ", "Enter", "Space"].includes(k)) buttons[Math.max(0, i)].click();
      if (ui.dialog === "result" && (k === "KeyQ" || k === "KeyE")) changePage(k === "KeyQ" ? -1 : 1);
      if (k.startsWith("Arrow")) {
        const d = k === "ArrowUp" || k === "ArrowLeft" ? -1 : 1;
        buttons[(i + d + buttons.length) % buttons.length].focus();
      }
      return;
    }
    if (!isPlaying()) return;
    held.add(k);
    if (["KeyZ", "Space", "Enter"].includes(k)) drop().catch(fail);
    if (k === "KeyQ" || k === "KeyE" || k === "KeyC") changePage(k === "KeyQ" ? -1 : k === "KeyE" ? 1 : 0);
  });
  window.addEventListener("keyup", e => held.delete(e.code));
  window.addEventListener("blur", () => held.clear());
  window.addEventListener("resize", () => { resize(); draw(); });
  document.addEventListener("visibilitychange", () => {
    held.clear();
    last = clock();
    if (gesture) unlockAudio();
  });
}

async function advancePlayer(dt) {
  const axis = Number(held.has("ArrowRight") || held.has("KeyD")) -
               Number(held.has("ArrowLeft") || held.has("KeyA"));
  elapsed = !state.active && axis ? elapsed + dt : 0;
  const ticks = state.active ? motion.step(dt, state) : Math.min(32, Math.floor(elapsed * state.physics_hz));
  if (!ticks || advancing || dropQueued) return;
  if (!state.active) elapsed -= ticks / state.physics_hz;
  advancing = true;
  try {
    await command({command: state.active ? "frame" : "advance", ticks, axis, aim: ui.x});
  } finally { advancing = false; }
}

function presentEnding() {
  if (endedAt === null || !menu.hidden) return;
  const age = ui.time - endedAt;
  state.objects.forEach((o, i) => { if (age >= i * 0.018) ui.sad.add(o.id); });
  if (age > 1.4) showMenu();
}

function frame(timestamp) {
  if (!running) return;
  // A queued animation timestamp can predate the initial shader compilation
  // or a resume. Never let it rewind the clock and skip the next poses.
  const now = Math.max(last, timestamp / 1000), dt = Math.min(0.333, now - last);
  last = now;
  if (!document.hidden && menu.hidden) {
    ui.time += dt;
    if (ui.intro && ui.time >= introLength) ui.intro = false;
    presentEnding();
    if (isPlaying()) advancePlayer(dt).catch(fail);
    draw();
  }
  requestAnimationFrame(frame);
}

async function start() {
  const options = {};
  if (query.has("opening_sequence")) options.opening_sequence = query.get("opening_sequence").split(",").map(Number);
  if (query.has("seed")) options.seed = query.get("seed");
  const [assets, game] = await Promise.all([loadClassic(profile), request("session", null, options)]);
  state = game.state;
  commands = new CommandQueue(transport(game.session, !manual));
  resize();
  renderer = new ClassicRenderer(desk, assets, playfield, query.get("raster"));
  introLength = assets.manifest.opening.reduce((sum, clip) => sum + clip.length, 0);
  playfield.addEventListener("webglcontextlost", () => {
    renderer.useCanvas();
    draw();
  });
  preferences();
  initRound();
  loading.hidden = true;
  bindInputs();
  if (manual) {
    // Deterministic runner for browser tests. Only ordinary engine commands
    // can change a board. Clock controls affect presentation, never physics.
    window.classic = {
      state: () => structuredClone(state),
      // A clean new episode without reloading the public client. The displayed
      // next token can lag the underlying queue by one presented frame.
      async reset(seed) {
        await commands.idle();
        await command({command: "reset", seed: String(seed)});
        initRound();
      },
      display: () => ({x: ui.x, next: nextPanel.token, preview: state.show_preview}),
      time(value, cloudStart = ui.cloudStart ?? 0.1522, introTime = null) {
        if (![value, cloudStart, introTime ?? 0].every(t => Number.isFinite(t) && t >= 0)) {
          throw Error("Invalid animation clock");
        }
        ui.time = value;
        if (nextPanel.landing === state.total_ticks) nextPanel.landingTime = value;
        ui.cloudStart = cloudStart;
        ui.introTime = introTime;
        ui.intro = introTime != null && introTime < introLength;
        draw();
      },
      async aim(position) { await command({command: "aim", aim: position}); draw(); },
      async drop() { await drop(); await commands.idle(); },
      async frame(ticks, axis = 0) {
        await command({command: "frame", ticks, axis, aim: ui.x});
        ui.time += ticks / state.physics_hz;
        draw();
        return structuredClone(state);
      },
      async advance(ticks, axis = 0) {
        if (!Number.isSafeInteger(ticks) || ticks < 0) throw Error("Invalid tick count");
        await commands.idle();
        while (ticks > 0 && isPlaying()) {
          const n = Math.min(32, ticks);
          await command({command: "advance", ticks: n, axis, aim: ui.x});
          ui.time += n / state.physics_hz;
          nextPanel.observe(state, ui.time);
          ticks -= n;
        }
        draw();
        return structuredClone(state);
      },
      // Present the same ending as the interactive player. No response
      // state is returned to a caller following only the public canvas.
      async present(ticks) {
        if (!Number.isSafeInteger(ticks) || ticks < 0 || ticks > 32) throw Error("Invalid presentation span");
        if (isPlaying()) await this.advance(ticks);
        else if (menu.hidden) ui.time += ticks / state.physics_hz;
        if (endedAt !== null && menu.hidden) {
          presentEnding();
          draw();
        }
      },
      export: () => command({command: "export"}),
    };
  } else {
    last = clock();
    requestAnimationFrame(frame);
  }
}

start().catch(fail);
