import {Colors, Surface, backgroundTexture, resolve} from "./classic-raster.js";
import {createPlayfield} from "./classic-webgl.js";
import {dialogBackground, dialogButtons, rankLabels} from "./classic-dialog.js";
import {openingSprites, OpeningSurface} from "./classic-effects.js";

const PPU = 108;
const CENTER = 960;
const xOf = x => CENTER + (x - 3.104) * PPU;
const yOf = y => 540 - (y - 4.349) * PPU;
const rgb = (r, g, b) => [r, g, b].map(v => v <= 10 ? v / 3294.6 : ((v / 255 + 0.055) / 1.055) ** 2.4);
// World-space TMP mesh colors are stored in linear Color32. Material
// properties (e.g. outline and underlay) stay in floating point.
const vertexColor = (...color) => rgb(...color).map(v => Math.floor(v * 255 + 1e-6) / 255);
const title = {outline: rgb(147, 100, 17), stroke: 0.255, dilate: 0.216, spacing: 20, padding: 8.5625,
  underlay: rgb(216, 173, 99), underlayWidth: 0.53685 / 2};
const scoreStyle = {outline: rgb(161, 93, 30), stroke: 0.264, spacing: 3, dilate: 0.1875,
  padding: 3.626, bold: 1.6875, rgb: rgb(255, 255, 254), bottom: rgb(255, 186, 40)};
const bestStyle = {rgb: vertexColor(246, 210, 148)};
const footerStyle = {rgb: vertexColor(123, 105, 53)};
const rankColors = [rgb(182, 157, 76), rgb(76, 129, 182), rgb(190, 117, 87)];
const scoreMotion = [[0.83, 0.1], [0.66, -0.12], [1, 0.12], [0.083, 0], [0.7, -0.1]];
const nextMotion = [[0.7, -0.15], [1, 0.15], [0.66, -0.11], [0.9, 0.11], [0.083, 0]];

// Both prefabs use looping relative DOTween sequences with OutQuad easing.
function floatOffset(time, steps) {
  let t = time % steps.reduce((n, step) => n + step[0], 0);
  let offset = 0;
  for (const [seconds, delta] of steps) {
    const u = Math.min(1, t / seconds);
    offset += delta * u * (2 - u);
    if (t <= seconds) break;
    t -= seconds;
  }
  return -offset * PPU;
}

const keyMasks = new WeakMap();
function makeKey(texture, x, y, w, h) {
  if (!keyMasks.has(texture)) keyMasks.set(texture, new Map());
  const byColumn = keyMasks.get(texture);
  if (byColumn.has(x)) return byColumn.get(x);
  const data = new Uint8Array(w * h * 4);
  for (let v = 0; v < h; ++v) {
    for (let u = 0; u < w; ++u) {
      const i = (v * w + u) * 4;
      data[i + 3] = texture.data[((y + v) * texture.width + x + u) * 4 + 3];
    }
  }
  const mask = {width: w, height: h, data, tint: footerStyle.rgb};
  byColumn.set(x, mask);
  return mask;
}

function drawFooter(target) {
  target.sprite("footer_background", CENTER, 1061.37);
  const keys = target.assets.textures.keyboard_buttons;
  for (const [col, x] of [[455, 1210.31], [8, 1348.12], [200, 1485.13], [264, 1674.91],
                           [326, 1700.03], [136, 1839.24]]) {
    target.sprite(makeKey(keys, col - 3, 4, 56, 56), x, 1060.56, 0.405);
  }
  for (const [label, x] of [["이동하기", 1272.94], ["떨어지기", 1410.15], ["차트 업데이트", 1573.545],
                           ["차트변경", 1763.56], ["메뉴", 1879.07]]) {
    target.text("RocknrollKo", label, x, 1061.37, 27, footerStyle);
  }
}

const buttonAreas = [[68, 507, 131, 576], [477, 507, 540, 576]];

function rankButtons(surface, offset) {
  // DOAnchorPosY, InOutSine down and back over 0.25 s each, then a 0.16 s hold.
  const y = 725.76 - 173 * 1.08 + offset;
  surface.sprite("LTriggerKeyboard", 302.28 - 188 * 1.08, y, 1.2);
  surface.sprite("RTriggerKeyboard", 302.28 + 191 * 1.08, y, 1.2);
}

function rankBoard(surface, page, previous, current) {
  const cx = 302.28, cy = 725.76, unit = 1.08;
  // The sRGB overlay pass samples on the native GPU's subpixel grid.
  surface.sprite("game_local_ranking_background", cx, cy - (surface.device ? 0.0007 : 0));
  surface.text("RocknrollOutlineKo", rankLabels[page % 3], cx, cy - 190 * unit,
               30.5 * unit, {rgb: rgb(250, 237, 200), outline: rgb(140, 94, 59),
                 stroke: 0.2, dilate: 0.2, spacing: 10.41, padding: 4.85});
  for (let i = 0; i < 3; ++i) {
    surface.text("RocknrollJa", String(previous[i] ?? "-----"), cx + 70 * unit,
                 cy - (64 - i * 70) * unit, 45 * unit, {rgb: rankColors[i], align: "right"});
  }
  const place = previous.filter(n => n > current).length;
  const ribbon = ["MyScoreGoldBg", "MyScoreSilverBg", "MyScoreBronzeBg", "MyScoreBg"][Math.min(place, 3)];
  const badge = ["GoldBadge", "SilverBadge", "BronzeBadge", "NormalBadgeMyself"][Math.min(place, 3)];
  surface.sprite(ribbon, cx, cy + 172 * unit, 453 * unit / surface.assets.textures[ribbon].width, unit);
  surface.sprite(badge, cx - 166 * unit, cy + 173.9 * unit);
  if (place > 2) surface.text("RocknrollJa", String(place + 1), cx - 166 * unit,
                               cy + 174 * unit, 23, {rgb: rgb(170, 114, 37)});
  surface.text("RocknrollJa", String(current), cx + 70 * unit, cy + 171 * unit,
               45 * unit, {rgb: rgb(166, 118, 32), align: "right"});
  for (let i = 0; i < 6; ++i) {
    surface.sprite(i === page ? "PageIndicatorActiveYellow" : "PageIndicatorInactive",
                   cx + (1.6 + (i - 2.5) * 125 / 6) * unit, cy + 233.8 * unit);
  }
}

function scorePanel(target, dy, current, best) {
  const x = 288.24, y = 239.76 + dy;
  target.sprite("game_current_score_background", x, y, 1.08 * 1.95);
  target.text("HudTitleKo", "점수", x, y - 1.433 * PPU, 6.4 * 10.8, title);
  target.text("CurrentScore", current, x, y - 0.244 * PPU, 7 * 10.8, scoreStyle);
  target.text("RocknrollJa", "BEST SCORE", x + 0.04 * PPU, y + 0.32 * PPU, 27, bestStyle);
  target.text("RocknrollJa", String(best), x + 0.005 * PPU, y + 0.693 * PPU, 43.2, bestStyle);
}

function nextPanel(target, dy, token) {
  const x = 1624.2, y = 271.08 + dy;
  target.sprite("game_next_fruit_background", x, y - 0.075 * PPU, 1.08 * 1.62);
  target.text("HudTitleKo", "다음", x, y - 1.236 * PPU, 5.24 * 10.8, title);
  if (token != null) target.sprite(target.assets.manifest.fruit[token], x, y - 0.075 * PPU);
}

function drawCloud(target, x, blink, emotion, stretch) {
  const y = 88.56, cx = x + 0.76 * PPU;
  target.sprite("poppy_body", cx, y, 1.08 * stretch, 1.08);
  if (emotion) target.sprite("poppy_mouth_" + emotion + "_large", cx - 5.076, y);
  else target.sprite("poppy_mouth", cx, y, 1.08 * stretch, 1.08);
  target.sprite("poppy_eye_" + (emotion === "sad" ? "sadness" : blink ? "close" : "open"),
                cx, y, 1.08 * stretch, 1.08);
}

function drawBoard(target, state, ui, blink, emotion, stretch) {
  const names = target.assets.manifest.fruit;
  const player = xOf(ui.x);
  const falling = !state.show_preview;
  if (!falling) target.rectangle(player, 572.4, 16 * 0.4 * 1.08, 864, [1, 1, 1]);
  drawCloud(target, player, blink, emotion, stretch);
  for (const fruit of state.objects) {
    const name = names[fruit.type] + (ui.sad.has(fruit.id) ? "_sadness" : "");
    target.sprite(name, xOf(fruit.x), yOf(fruit.y), 1.08, 1.08, fruit.angle, 1, fruit.mask);
  }
  if (!falling && state.current_token != null) {
    const name = names[state.current_token] + (ui.shiver != null ? "_sadness" : "");
    const offset = (ui.shiver ?? 0) * PPU;
    target.sprite(name, player + offset, yOf(state.drop_height) - offset, 1.08, 1.08, Math.PI / 4);
  }
  target.sprite("game_fruits_box_frontbar", 956.76, 252.72);
}

const playfield = [555, 0, 1430, 1038];
const areaOf = box => (box[2] - box[0]) * (box[3] - box[1]);

function drawBackdrop(target, background) {
  target.sprite(background, 960, 540, 1.08 * 0.9271);
  target.sprite("game_fruits_box", 960, 597.24, 1.08 * 0.975);
  target.sprite("game_evolution_circle", 1638.24, 751.68, 1.08 * 0.9);
  target.text("HudTitleKo", "진화의 고리", 1638.24, 751.68 - 2.01 * PPU, 5.4 * 10.8, title);
  drawFooter(target);
}

// Retain both the old and the new bounds. A moving object may expose the
// guide or a stationary fruit below it. Replay all layers inside each clip.
function dirtyRegions(old, current, scale) {
  if (!old) return [playfield];
  const rects = [];
  const pad = Math.ceil(2 / scale);
  function include([l, t, r, b]) {
    let box = [Math.max(playfield[0], l - pad), Math.max(0, t - pad),
               Math.min(playfield[2], r + pad), Math.min(playfield[3], b + pad)];
    if (box[0] >= box[2] || box[1] >= box[3]) return;
    // Keep disjoint areas separate, especially the thin, tall aiming line.
    for (let i = rects.length - 1; i >= 0; --i) {
      const a = rects[i];
      const united = [Math.min(a[0], box[0]), Math.min(a[1], box[1]),
                      Math.max(a[2], box[2]), Math.max(a[3], box[3])];
      if (areaOf(united) <= (areaOf(a) + areaOf(box)) * 1.15) {
        rects.splice(i, 1);
        box = united;
      }
    }
    rects.push(box);
  }
  for (const [id, item] of current) {
    const before = old.get(id);
    if (before?.key === item.key) continue;
    if (before) include(before.bounds);
    include(item.bounds);
  }
  for (const [id, item] of old) if (!current.has(id)) include(item.bounds);
  if (rects.length > 16 || rects.reduce((n, r) => n + areaOf(r), 0) > areaOf(playfield)) return [playfield];
  return rects;
}

function boardParts(assets, state, ui, blink, emotion, stretch) {
  const x = xOf(ui.x), map = new Map();
  map.set("cloud", {key: [x, blink, emotion, stretch].join(","), bounds: [x - 36, 0, x + 200, 178]});
  if (state.show_preview) {
    map.set("line", {key: x, bounds: [x - 4, 140, x + 4, 1005]});
    map.set("held", {key: [x, state.current_token, ui.shiver].join(","), bounds: [x - 110, 30, x + 110, 251]});
  }
  for (const o of state.objects) {
    const image = assets.textures[assets.manifest.fruit[o.type]];
    const radius = Math.hypot(image.width, image.height) * 0.54;
    const cx = xOf(o.x), cy = yOf(o.y);
    map.set(o.id, {key: [o.type, o.x, o.y, o.angle, o.mask, ui.sad.has(o.id)].join(","),
                   bounds: [cx - radius, cy - radius, cx + radius, cy + radius]});
  }
  return map;
}

// Rasterize the scene once and update just the changed screen regions. All
// physics objects come from the engine, including their pivots and rotations.
export class ClassicRenderer {
  constructor(canvas, assets, layer = null, mode = null) {
    this.canvas = canvas;
    this.assets = assets;
    this.ctx = canvas.getContext("2d", {alpha: false});
    this.colors = new Colors(assets);
    this.layer = layer;
    this.gpu = createPlayfield(layer, assets, this.colors, mode);
    if (layer) layer.hidden = !this.gpu;
    if (this.gpu?.device) return;
    this.background = backgroundTexture(assets, this.colors);
    this.reset();
  }

  useCanvas() {
    this.gpu = null;
    this.layer.hidden = true;
    if (!this.background) {
      this.background = backgroundTexture(this.assets, this.colors);
      this.reset();
    }
    this.lastPlay = null;
  }

  reset() {
    const width = this.canvas.width, height = this.canvas.height;
    this.scale = width / 1920;
    const w = Math.floor(width * 0.8), h = Math.floor(height * 0.8);
    this.scene = new Surface(w, h, this.assets, this.colors);
    this.image = this.ctx.createImageData(width, height);
    this.view = new Surface(width, height, this.assets, this.colors, "srgb", this.image.data);
    const t = this.scene;
    drawBackdrop(t, this.background);
    this.base = t.pixels.slice();
    if (this.gpu && !this.gpu.resize(t, this.base, playfield)) this.useCanvas();
    this.dialogKey = "";
    this.dialogBase = null;
    this.opening = false;
    this.openingBase = null;
    this.first = true;
    this.lastScore = this.lastNext = this.lastRanks = "";
    this.panelSide = 0;
    this.lastPlay = null;
  }

  restore([x0, y0, x1, y1]) {
    const {width, pixels, scale} = this.scene;
    const start = Math.floor(x0 * scale), end = Math.ceil(x1 * scale);
    for (let y = Math.floor(y0 * scale); y < Math.ceil(y1 * scale); ++y) {
      const i = (y * width + start) * 3;
      pixels.set(this.base.subarray(i, (y * width + end) * 3), i);
    }
  }

  bounds(area) {
    const s = this.scale;
    return area.map(n => Math.round(s * n));
  }

  buttons(save) {
    const {data, width} = this.image;
    if (save) this.buttonCache = [];
    let k = 0;
    for (const area of buttonAreas) {
      const [l, t, r, b] = this.bounds(area);
      for (let y = t; y < b; ++y) {
        const i = (y * width + l) * 4;
        if (save) this.buttonCache.push(data.slice(i, i + (r - l) * 4));
        else data.set(this.buttonCache[k++], i);
      }
    }
    rankButtons(this.view, this.buttonY);
  }

  present(area, ranks, state, ui) {
    const [l, t, r, b] = this.bounds(area);
    resolve(this.scene, this.view, l, t, r, b);
    if (ranks) {
      const board = ui.lastBoard ?? ui;
      rankBoard(this.view, board.page, board.previous, +state.score);
      this.buttons(true);
    }
    if (ui.dialog) {
      const preview = ui.dialog === "result" ? {
        width: this.image.width, height: this.image.height, data: this.image.data.slice()
      } : null;
      dialogBackground(this.view, state, ui, preview);
      this.dialogBase = this.image.data.slice();
      dialogButtons(this.view, ui);
      this.selected = ui.selected;
    }
    if (!this.opening) this.flush(area);
  }

  flush(area) {
    const [l, t, r, b] = this.bounds(area);
    const {present} = this.colors, {data, width} = this.image;
    if (this.colors.mesa) {
      for (let y = t; y < b; ++y) {
        for (let i = 4 * (y * width + l), end = i + (r - l) * 4; i < end; i += 4) {
          data[i] = present[data[i]];
          data[i + 1] = present[data[i + 1]];
          data[i + 2] = present[data[i + 2]];
        }
      }
    }
    this.ctx.putImageData(this.image, 0, 0, l, t, r - l, b - t);
  }

  drawDevice(state, ui, blink, emotion, stretch, dScore, dNext) {
    const target = this.gpu;
    const board = ui.lastBoard ?? ui;
    target.begin();
    drawBackdrop(target, target.background);
    scorePanel(target, dScore, state.score, board.best);
    nextPanel(target, dNext, state.next_token);
    drawBoard(target, state, ui, blink, emotion, stretch);
    target.resolve();
    rankBoard(target, board.page, board.previous, +state.score);
    rankButtons(target, this.buttonY);
    if (ui.dialog) {
      const preview = ui.dialog === "result" ? target.snapshot() : null;
      dialogBackground(target, state, ui, preview);
      dialogButtons(target, ui);
    } else if (ui.intro) {
      target.drawOpening(openingSprites(this.assets.manifest, ui.introTime ?? ui.time), this.colors);
    }
    target.present();
  }

  draw(state, ui) {
    const dScore = floatOffset(ui.time, scoreMotion), dNext = floatOffset(ui.time, nextMotion);
    const cloudTime = Math.max(0, ui.time - (ui.cloudStart ?? 0.1522));
    // PoppyAnimation.StateNormal waits 1.75 seconds, then blinks twice.
    const cycle = cloudTime % 2.05;
    const blink = cycle >= 1.75 && (cycle < 1.85 || cycle >= 1.95);
    const phase = Math.min(0.48, cloudTime % 0.56);
    const stretch = 1 + 0.02 * (1 - Math.cos(phase * Math.PI / 0.24));
    const emotion = state.termination_reason ? "sad" : "";
    const lastButtonY = this.buttonY;
    this.buttonY = 2.7 * (1 - Math.cos(Math.PI * Math.min(0.5, ui.time % 0.66) / 0.25));
    if (this.gpu?.device) {
      try {
        this.drawDevice(state, ui, blink, emotion, stretch, dScore, dNext);
        return;
      } catch (error) {
        console.warn("Native WebGL rendering unavailable. Using Canvas.", error);
        this.useCanvas();
      }
    }
    if (this.canvas.width !== this.image.width || this.canvas.height !== this.image.height) this.reset();
    if (this.opening !== !!ui.intro) {
      this.opening = !!ui.intro;
      this.first = true;
      this.openingBase = this.lastPlay = null;
      this.restore(playfield);
      if (this.layer) this.layer.hidden = !this.gpu;
    }
    if (this.openingBase) this.image.data.set(this.openingBase);
    // A modal covers both the board and HUD. Render the whole paused scene
    // once into the same sRGB target, then reuse it for focus changes.
    const dialogKey = ui.dialog ? [ui.dialog, ui.page, ui.time, state.total_ticks].join(",") : "";
    if (dialogKey !== this.dialogKey) {
      this.dialogKey = dialogKey;
      this.dialogBase = this.lastPlay = null;
      this.first = true;
      if (this.layer) this.layer.hidden = !this.gpu || !!ui.dialog;
      this.restore(playfield);
    } else if (this.dialogBase) {
      if (this.selected !== ui.selected) {
        this.image.data.set(this.dialogBase);
        dialogButtons(this.view, ui);
        this.selected = ui.selected;
        this.flush([0, 0, 1920, 1080]);
      }
      return;
    }
    const gpu = this.gpu && !ui.dialog && !this.opening;
    const parts = gpu ? null : boardParts(this.assets, state, ui, blink, emotion, stretch);
    const changed = gpu ? [] : dirtyRegions(this.lastPlay, parts, this.scale);
    if (gpu) {
      this.gpu.begin();
      drawBoard(this.gpu, state, ui, blink, emotion, stretch);
      this.gpu.present();
    }
    // Switching result pages must not change the final board's thumbnail.
    const board = ui.lastBoard ?? ui;
    const scoreKey = [state.score, board.best].join(",");
    const ranksChanged = board.previous !== this.lastRanks || this.lastScore !== scoreKey;
    const left = [100, 16, 478, 437], right = [1466, 75, 1784, 437];
    const rank = [38, 438, 555, 1026];
    // Stagger only the idle bobbing on the two detached panels. Score and
    // token changes, inputs and physics poses are presented immediately.
    const stagger = ui.realtime && this.scale > 0.6;
    const score = this.first || this.lastScore !== scoreKey ||
                  ((!stagger || this.panelSide === 0) && this.scoreOffset !== dScore);
    const next = this.first || this.lastNext !== state.next_token ||
                 ((!stagger || this.panelSide === 1) && this.nextOffset !== dNext);
    this.panelSide ^= 1;
    if (score) {
      this.restore(left);
      scorePanel(this.scene, dScore, state.score, board.best);
      this.scoreOffset = dScore;
    }
    if (next) {
      this.restore(right);
      nextPanel(this.scene, dNext, state.next_token);
      this.nextOffset = dNext;
    }
    for (const box of changed) {
      this.restore(box);
      this.scene.clip(box);
      drawBoard(this.scene, state, ui, blink, emotion, stretch);
    }
    this.scene.clip();
    if (this.first) {
      this.present([0, 0, 1920, 1080], true, state, ui);
    } else {
      if (score) this.present(left, false, state, ui);
      if (next) this.present(right, false, state, ui);
      for (const box of changed) this.present(box, false, state, ui);
      if (ranksChanged) this.present(rank, true, state, ui);
      else if (this.buttonY !== lastButtonY) {
        this.buttons(false);
        if (!this.opening) for (const area of buttonAreas) this.flush(area);
      }
    }
    if (this.opening) {
      const sprites = openingSprites(this.assets.manifest, ui.introTime ?? ui.time);
      if (this.gpu) {
        try {
          this.gpu.drawOpening(this.image, sprites);
        } catch (error) {
          console.warn("Using Canvas for this device.", error);
          this.useCanvas();
        }
      }
      if (!this.gpu) {
        this.openingBase ??= new Uint8ClampedArray(this.image.data.length);
        this.openingBase.set(this.image.data);
        this.camera ??= new OpeningSurface(this.assets, this.colors);
        this.camera.draw(sprites, this.view);
        this.flush([0, 0, 1920, 1080]);
      }
    }
    this.first = false;
    this.lastScore = scoreKey;
    this.lastNext = state.next_token;
    this.lastPlay = parts;
    this.lastRanks = board.previous;
  }
}
