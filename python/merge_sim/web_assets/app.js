"use strict";

const $ = (id) => document.getElementById(id);
const board = $("board");
const context = board.getContext("2d");
const fruitStages = $("fruit-stages");
const palette = ["#85a5ff", "#f8a0b6", "#ffd184", "#8ce4bf", "#c5a6ff", "#ffa28c", "#7ed9f4", "#e8eb8d"];
const boardFloor = new Image();
boardFloor.addEventListener("load", update, { once: true });
boardFloor.src = "/suikagame/board-floor.png";
const boardFloorDesktop = new Image();
boardFloorDesktop.addEventListener("load", update, { once: true });
boardFloorDesktop.src = "/suikagame/board-floor-desktop.png";
const hitnumberAtlas = new Image();
hitnumberAtlas.addEventListener("load", () => {
  if (view) drawScore(view.score);
  update();
}, { once: true });
hitnumberAtlas.src = "/suikagame/hitnumber-atlas.png";
const integer = new Intl.NumberFormat("ko-KR");
const termination = {
  danger_line: "위험선 초과",
  max_turns: "최대 턴 도달",
  invalid_physics_state: "물리 상태 오류",
  object_out_of_bounds: "토큰이 보드를 벗어남",
};
let session;
let view;
let queued = Promise.resolve();
let pending = 0;
let paused = false;
let autoReplay = false;
let replayFile = "";
let tickCredit = 0;
let lastFrame = 0;
let renderState = null;
let renderStateAt = 0;
let playHasAim = false;
let playAimPosition = null;
let desktopDropAnimation = null;
let desktopDropTimer = 0;
let desktopPreviewHiddenUntil = 0;
let desktopAcceptedDrops = 0;
let desktopDropReadyAt = 0;
const deferredDesktopDrops = [];
const mergeEffects = [];
const mergeTweens = new Map();
let mergeEffectSerial = 0;

const mergeEffectSprites = [
  ["effect-cherry-a.png", "effect-cherry-b.png"],
  ["effect-pink-a.png", "effect-pink-b.png"],
  ["effect-orange-a.png", "effect-orange-b.png"],
].map((files) => files.map((file) => {
  const image = new Image();
  image.addEventListener("load", update, { once: true });
  image.src = "/suikagame/" + file;
  return image;
}));

const fruits = [
  ["cherry", "포도"],
  ["strawberry", "체리"],
  ["grape", "오렌지"],
  ["pear", "레몬"],
  ["orange", "키위"],
  ["apple", "토마토"],
  ["lemon", "복숭아"],
  ["peach", "복숭아"],
  ["pineapple", "파인애플"],
  ["melon", "멜론"],
  ["watermelon", "수박"],
].map(([file, name]) => {
  const image = new Image(25, 25);
  image.alt = name;
  image.title = name;
  image.addEventListener("load", update, { once: true });
  image.src = "/suikagame/" + file + ".png";
  const stage = document.createElement("li");
  stage.append(image);
  fruitStages.append(stage);
  return { image, name };
});

function color(type) {
  return palette[type] ?? ("hsl(" + (137.508 * type % 360) + " 70% 73%)");
}

function clamp(value, min, max) { return Math.max(min, Math.min(max, value)); }
function selected() { return Number($("action").value); }
function isPlayView() { return document.body.dataset.view === "play"; }

function openOverlay(id) {
  const overlay = $(id);
  if (!overlay) return;
  overlay.hidden = false;
  requestAnimationFrame(() => overlay.classList.add("open"));
  overlay.querySelector("[data-close-overlay]")?.focus();
}

function closeOverlay(overlay) {
  if (!overlay) return;
  overlay.classList.remove("open");
  setTimeout(() => { if (!overlay.classList.contains("open")) overlay.hidden = true; }, 180);
}

function fruitFor(type) {
  return view.radii.length === fruits.length ? fruits[type] : undefined;
}

function drawFruit(ctx, x, y, radius, type, angle = 0) {
  const image = fruitFor(type)?.image;
  if (!image?.naturalWidth) return false;
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(-angle);
  ctx.drawImage(image, -radius, -radius, radius * 2, radius * 2);
  ctx.restore();
  return true;
}

function token(ctx, x, y, radius, type, angle = 0) {
  radius = Math.max(1, radius);
  if (drawFruit(ctx, x, y, radius, type, angle)) return;
  const fill = ctx.createRadialGradient(x - radius * .35, y - radius * .38, 0, x, y, radius * 1.16);
  fill.addColorStop(0, "#ffffff");
  fill.addColorStop(.55, color(type));
  fill.addColorStop(1, color(type));
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, 2 * Math.PI);
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.strokeStyle = "rgba(24, 32, 62, .36)";
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.fillStyle = "#21294a";
  ctx.font = "750 " + Math.max(7, Math.min(24, radius * 1.02)) + "px system-ui";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(String(type), x, y + .4);
}

function preview(id, type) {
  const canvas = $(id);
  const key = type + ":" + Boolean(fruitFor(type)?.image.naturalWidth);
  if (canvas.dataset.preview === key) return;
  canvas.dataset.preview = key;
  const ctx = canvas.getContext("2d");
  if (id === "play-next-token") {
    const width = canvas.clientWidth || 26;
    const height = canvas.clientHeight || 26;
    const ratio = Math.min(window.devicePixelRatio || 1, 2.5);
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    drawFruit(ctx, width / 2, height / 2, width * 36 / 84 * .98, type);
    return;
  }
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  token(ctx, 42, 42, 36, type);
}

function drawScore(value) {
  const canvas = $("play-score-glyphs");
  if (!canvas || !hitnumberAtlas.naturalWidth) return;
  const ctx = canvas.getContext("2d");
  const width = canvas.clientWidth || 84;
  const height = canvas.clientHeight || 45;
  const pixelScale = ($("play-hud")?.clientWidth || 430) / 720;
  const fontScale = .8 * 60 / 52;
  const digitWidth = 66 * fontScale * pixelScale;
  const digitHeight = 60 * fontScale * pixelScale;
  const digits = String(value ?? "0").replace(/[^0-9]/g, "0");
  const ratio = Math.min(window.devicePixelRatio || 1, 2.5);
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  const startX = (width - digits.length * digitWidth) / 2 - .5;
  for (const [index, digit] of [...digits].entries()) {
    ctx.drawImage(hitnumberAtlas, Number(digit) * 66, 0, 66, 60,
      startX + index * digitWidth, 3.5, digitWidth, digitHeight);
  }
}

function geometry() {
  const width = board.clientWidth;
  const height = board.clientHeight;
  if (isPlayView()) {
    const playWidth = $("play-hud").clientWidth;
    const bottom = Math.min(height - 24, (playWidth * 11.6) / 7.2);
    const scale = Math.min(playWidth / view.board_width, (bottom - 40) / view.board_height);
    return { width, height, scale, left: (width - view.board_width * scale) / 2, bottom };
  }
  const scale = Math.min((width - 64) / view.board_width, (height - 56) / view.board_height);
  return { width, height, scale,
    left: (width - view.board_width * scale) / 2,
    bottom: (height + view.board_height * scale) / 2 - 3 };
}

function stateForRender(now = performance.now()) {
  if (!renderState || !isPlayView() || window.innerWidth <= 425 || !renderState.active) {
    return renderState ?? view;
  }
  const elapsed = clamp((now - renderStateAt) / 1000, 0, .045);
  if (elapsed <= 0 || !renderState.objects.length) return renderState;
  return {
    ...renderState,
    objects: renderState.objects.map((obj) => ({
      ...obj,
      x: obj.x + obj.vx * elapsed,
      y: obj.y + obj.vy * elapsed - 4.5 * elapsed * elapsed,
    })),
  };
}

function startMergeEffects(previous, next) {
  if (!isPlayView() || !previous || !next) return;
  let previousScore;
  let nextScore;
  try {
    previousScore = BigInt(previous.score);
    nextScore = BigInt(next.score);
  } catch {
    return;
  }
  if (next.turn < previous.turn || nextScore < previousScore) {
    mergeEffects.length = 0;
    return;
  }
  if (nextScore <= previousScore) return;

  const previousIds = new Set(previous.objects.map((object) => object.id));
  const results = next.objects.filter((object) => !previousIds.has(object.id));
  for (const result of results) mergeTweens.set(result.id, performance.now());
  for (const result of results.slice(0, 4)) {
    const seed = ++mergeEffectSerial;
    const particles = Array.from({ length: 30 }, (_, index) => {
      const phase = seed * 1.61803398875 + index * 2.39996322973;
      const unit = (Math.sin(phase * 1.73) + 1) / 2;
      const angle = phase % (2 * Math.PI);
      const distance = .35 + unit * .45;
      return {
        dx: Math.cos(angle) * distance,
        dy: Math.sin(angle) * distance,
        scale: 1.3 + unit * 1.0,
        rotation: phase * .7,
        sprite: index & 1,
      };
    });
    mergeEffects.push({
      x: result.x,
      y: result.y,
      type: result.type,
      started: performance.now() - 100,
      particles,
    });
  }
}

function mergeScale(id, now) {
  const started = mergeTweens.get(id);
  if (started === undefined) return 1;
  const progress = clamp((now - started) / 500, 0, 1);
  if (progress >= 1) {
    mergeTweens.delete(id);
    return 1;
  }
  const t = progress - 1;
  return 1 + 2.70158 * t * t * t + 1.70158 * t * t;
}

function drawMergeEffects(ctx, drawable, now, fieldWidth, toX, toY) {
  if (!mergeEffects.length) return;
  const pixelsPerPhysicsUnit = fieldWidth / (drawable.board_width * 100);
  for (let effectIndex = mergeEffects.length - 1; effectIndex >= 0; effectIndex--) {
    const effect = mergeEffects[effectIndex];
    const age = (now - effect.started) / 1000;
    if (age >= 1.7) {
      mergeEffects.splice(effectIndex, 1);
      continue;
    }
    const sprites = mergeEffectSprites[effect.type === 0 ? 0 : effect.type === 3 ? 2 : 1];
    const spread = 1 - Math.pow(1 - clamp(age / .25, 0, 1), 3);
    const scaleFade = clamp(1 - age / .75, 0, 1);
    const alpha = age < 1.2 ? 1 : clamp(1 - (age - 1.2) / .55, 0, 1);
    for (const particle of effect.particles) {
      const x = effect.x + particle.dx * spread;
      const y = effect.y + particle.dy * spread;
      const image = sprites[particle.sprite];
      if (!image?.naturalWidth) continue;
      const particleScale = .3 + (particle.scale - .3) * scaleFade;
      const size = image.naturalWidth * pixelsPerPhysicsUnit * particleScale;
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.translate(toX(x), toY(y));
      ctx.rotate(particle.rotation + age * 4);
      ctx.drawImage(image, -size / 2, -size / 2, size, size);
      ctx.restore();
    }
  }
}

function draw(now = performance.now()) {
  if (!view || !board.clientWidth) return;
  if (desktopDropAnimation?.accepted &&
      now >= desktopDropAnimation.started + desktopDropAnimation.hold + desktopDropAnimation.duration) {
    desktopDropAnimation = null;
  }
  const drawable = stateForRender(now);
  const { width, height, scale, left, bottom } = geometry();
  if (scale <= 0) return;
  const fieldWidth = drawable.board_width * scale;
  const ratio = Math.min(window.devicePixelRatio || 1, 2.5);
  if (board.width !== Math.round(width * ratio) || board.height !== Math.round(height * ratio)) {
    board.width = Math.round(width * ratio);
    board.height = Math.round(height * ratio);
  }
  const ctx = context;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  const fieldHeight = drawable.board_height * scale;
  const top = bottom - fieldHeight;
  const toX = (x) => left + x * scale;
  const toY = (y) => bottom - y * scale;
  const right = left + fieldWidth;
  const action = drawable.replay ? drawable.replay.next_action : selected();
  const desktopDrop = isPlayView() && width > 425 ? desktopDropAnimation : null;
  const desktopDropProgress = desktopDrop
    ? clamp((now - desktopDrop.started - desktopDrop.hold) / desktopDrop.duration, 0, 1)
    : 0;
  const desktopDropPosition = desktopDrop
    ? desktopDrop.start + (desktopDrop.position - desktopDrop.start) * desktopDropProgress
    : null;
  const desktopPreviewProgress = isPlayView() && width > 425 && !desktopDrop
    ? clamp((now - desktopPreviewHiddenUntil) / 250, 0, 1)
    : 1;
  const desktopPreviewScale = 1 - Math.pow(1 - desktopPreviewProgress, 3);
  const worldDropPosition = desktopDropPosition !== null
    ? desktopDropPosition
    : isPlayView() && playHasAim && playAimPosition !== null
    ? playAimPosition
    : isPlayView() && !playHasAim && !drawable.replay
      ? drawable.board_width / 2
      : drawable.min_x + action * (drawable.max_x - drawable.min_x) / (drawable.action_bins - 1);
  const previewAllowed = desktopDrop || drawable.can_drop ||
    (isPlayView() && width > 425 && drawable.active && now >= desktopPreviewHiddenUntil);
  const dropX = previewAllowed && action !== null
    ? toX(worldDropPosition)
    : null;

  if (isPlayView()) {
    ctx.clearRect(0, 0, width, height);
    if (width > 425 && boardFloorDesktop.naturalWidth) {
      // The reference floor is part of the scrolled page, so it must move
      // with the canvas instead of staying pinned to viewport y=749.
      const floorY = 749 - 56;
      ctx.drawImage(boardFloorDesktop, left, floorY);
      const floorEnd = floorY + boardFloorDesktop.naturalHeight;
      if (floorEnd < height) {
        ctx.fillStyle = "#29a5bb";
        ctx.fillRect(left, floorEnd, fieldWidth, height - floorEnd);
      }
    } else if (boardFloor.naturalWidth) {
      const floorHeight = fieldWidth * boardFloor.naturalHeight / boardFloor.naturalWidth;
      ctx.drawImage(boardFloor, left, Math.round(bottom) - 1, fieldWidth, floorHeight);
    } else {
      const floorHeight = width <= 425 ? 9 : 11.35;
      ctx.fillStyle = "#29a5bb";
      ctx.fillRect(left, bottom + floorHeight, fieldWidth, height - bottom - floorHeight);
      const floor = ctx.createLinearGradient(0, bottom, 0, bottom + floorHeight);
      floor.addColorStop(0, "#ffe66e");
      floor.addColorStop(.15, "#ffea6f");
      floor.addColorStop(.45, "#f5d86a");
      floor.addColorStop(.72, "#f3d66a");
      floor.addColorStop(1, "#b8a75b");
      ctx.beginPath();
      ctx.roundRect(left + 4, bottom, Math.max(0, fieldWidth - 8), floorHeight, 6);
      ctx.fillStyle = floor;
      ctx.fill();
    }
    for (const obj of drawable.objects) {
      if (desktopDrop?.accepted && desktopDrop.objectId === obj.id) continue;
      const radius = drawable.radii[obj.type] * scale * mergeScale(obj.id, now);
      token(ctx, toX(obj.x), toY(obj.y), radius, obj.type, width > 425 ? 0 : obj.angle);
    }
    drawMergeEffects(ctx, drawable, now, fieldWidth, toX, toY);
    if (dropX !== null && (!pending || (width > 425 && drawable.active))) {
      const radius = drawable.radii[drawable.current_token] * scale *
        (desktopDrop ? 1 : desktopPreviewScale);
      const tokenTop = isPlayView() && width <= 425
        ? 42.5
        : desktopDrop ? 52.33 : 52.5;
      token(ctx, dropX, Math.max(tokenTop, radius + 3), radius, drawable.current_token);
    }
    return;
  }

  const outer = ctx.createLinearGradient(0, 0, width, height);
  outer.addColorStop(0, "#171e35");
  outer.addColorStop(1, "#10182b");
  ctx.fillStyle = outer;
  ctx.fillRect(0, 0, width, height);
  ctx.fillStyle = "#1c2640";
  ctx.fillRect(left, top, fieldWidth, fieldHeight);

  ctx.beginPath();
  ctx.rect(left, top, fieldWidth, fieldHeight);
  ctx.save();
  ctx.clip();
  const dangerY = toY(drawable.danger_line);
  ctx.fillStyle = "rgba(255, 121, 127, .06)";
  ctx.fillRect(left, top, fieldWidth, Math.max(0, dangerY - top));
  ctx.beginPath();
  ctx.strokeStyle = "rgba(154, 176, 223, .16)";
  ctx.lineWidth = 1;
  const yInterval = Math.max(1, Math.ceil(drawable.board_height / 10));
  const xInterval = Math.max(1, Math.ceil(drawable.board_width / 9));
  for (let y = yInterval; y < drawable.board_height; y += yInterval) {
    ctx.moveTo(left, toY(y)); ctx.lineTo(right, toY(y));
  }
  for (let x = xInterval; x < drawable.board_width; x += xInterval) {
    ctx.moveTo(toX(x), top); ctx.lineTo(toX(x), bottom);
  }
  ctx.stroke();

  ctx.beginPath();
  ctx.setLineDash([6, 5]);
  ctx.strokeStyle = "#ef909a";
  ctx.moveTo(left, dangerY); ctx.lineTo(right, dangerY);
  ctx.stroke();
  ctx.setLineDash([]);

  if (dropX !== null) {
    const dropY = toY(drawable.drop_height);
    ctx.beginPath();
    ctx.strokeStyle = "rgba(197, 212, 248, .55)";
    ctx.setLineDash([3, 6]);
    ctx.moveTo(dropX, dropY); ctx.lineTo(dropX, bottom);
    ctx.stroke();
    ctx.setLineDash([]);
    const radius = Math.max(2, drawable.radii[drawable.current_token] * scale);
    ctx.save();
    ctx.globalAlpha = .7;
    drawFruit(ctx, dropX, dropY, radius, drawable.current_token);
    ctx.restore();
    ctx.beginPath();
    ctx.arc(dropX, dropY, radius, 0, 2 * Math.PI);
    ctx.fillStyle = "rgba(205, 214, 245, .16)";
    ctx.fill();
    ctx.strokeStyle = color(drawable.current_token);
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }

  for (const obj of drawable.objects) {
    const x = toX(obj.x), y = toY(obj.y);
    token(ctx, x, y, drawable.radii[obj.type] * scale, obj.type, obj.angle);
    if ($("velocity").checked && Math.hypot(obj.vx, obj.vy) > .08) {
      const tx = toX(obj.x + obj.vx * .16), ty = toY(obj.y + obj.vy * .16);
      const angle = Math.atan2(ty - y, tx - x);
      ctx.beginPath();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1.7;
      ctx.moveTo(x, y); ctx.lineTo(tx, ty);
      for (const offset of [-.55, .55]) {
        ctx.moveTo(tx, ty);
        ctx.lineTo(tx - 5 * Math.cos(angle + offset), ty - 5 * Math.sin(angle + offset));
      }
      ctx.stroke();
    }
  }
  if ($("contacts").checked) {
    for (const collision of drawable.contacts.slice(-40)) {
      ctx.beginPath();
      ctx.arc(toX(collision.x), toY(collision.y), 3, 0, 2 * Math.PI);
      ctx.strokeStyle = "#fff1a0";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }
  ctx.restore();

  ctx.beginPath();
  ctx.strokeStyle = "#90a2c7";
  ctx.lineWidth = 1.4;
  ctx.moveTo(left, top); ctx.lineTo(left, bottom); ctx.lineTo(right, bottom); ctx.lineTo(right, top);
  ctx.stroke();
  ctx.font = "10px system-ui";
  ctx.textBaseline = "middle";
  ctx.textAlign = "right";
  ctx.fillStyle = "#a3b3d3";
  for (let y = 0; y <= drawable.board_height; y += 2 * yInterval) ctx.fillText(String(y), left - 9, toY(y));
  ctx.textAlign = "center";
  for (let x = 0; x <= drawable.board_width; x += 2 * xInterval) ctx.fillText(String(x), toX(x), bottom + 15);
  ctx.textAlign = "right";
  ctx.fillStyle = "#f5a3ad";
  ctx.fillText("위험선", right - 8, Math.max(top + 8, dangerY - 8));
}

function showNotice(message, error = false) {
  const notice = $("notice");
  notice.textContent = message;
  notice.classList.toggle("error", error);
  notice.hidden = !message;
}

function replayFinished() {
  return view?.replay && (view.replay.error || view.replay.index >= view.replay.total);
}

function ready() {
  return view && !view.termination_reason && !replayFinished();
}

function update() {
  if (!view) return;
  // Keep the live state observable to the desktop comparison harness.  These
  // attributes are inert in the UI and make it possible to verify that a
  // physical drop was accepted rather than silently ignored while settling.
  document.body.dataset.simTurn = String(view.turn);
  document.body.dataset.simActive = String(Boolean(view.active));
  document.body.dataset.simCurrent = String(view.current_token);
  document.body.dataset.simNext = String(view.next_token);
  const isReady = Boolean(ready());
  const replay = view.replay;
  const status = $("run-status");
  status.textContent = termination[view.termination_reason] ?? (
    replay?.error ? "검증 실패" : replayFinished() ? "재생 완료" :
    paused && view.active ? "일시정지" : view.active ? "물리 진행 중" :
    view.decision_timeout && !isPlayView() ? "결정 제한 도달" : "투하 대기"
  );
  status.classList.toggle("running", view.active && !paused);
  status.classList.toggle("ended", Boolean(view.termination_reason || replay?.error));

  $("drop").textContent = replay ? "재생" : "투하";
  const desktopPlay = isPlayView() && window.innerWidth > 425;
  $("drop").disabled = !isReady || (view.active && !desktopPlay) || Boolean(pending && !desktopPlay);
  $("play-end").hidden = !view.termination_reason;
  $("play-reset").disabled = Boolean(pending);
  $("pause").textContent = paused && view.active ? "계속" : "일시정지";
  $("pause").disabled = !view.active && !autoReplay;
  $("tick").disabled = !isReady;
  $("step").disabled = !isReady;
  $("action").max = view.action_bins - 1;
  $("action").disabled = !isReady || view.active || Boolean(replay);
  $("position").textContent = (replay?.next_action ?? selected()) + " / " + (view.action_bins - 1);
  const score = integer.format(BigInt(view.score));
  $("score").textContent = score;
  $("play-score").setAttribute("data-score", score);
  drawScore(score);
  $("reward").textContent = "+" + integer.format(BigInt(view.reward));
  $("reward").hidden = view.reward === "0";
  $("turn").textContent = integer.format(view.turn);
  $("ticks").textContent = integer.format(view.total_ticks);
  $("merges").textContent = integer.format(view.merge_count);
  $("frequency").textContent = "Box2D · " + view.physics_hz + " Hz";
  $("current-type").textContent = fruitFor(view.current_token)?.name ?? ("타입 " + view.current_token);
  const nextType = fruitFor(view.next_token)?.name ?? ("타입 " + view.next_token);
  $("next-type").textContent = nextType;
  $("play-next-type").textContent = nextType;
  fruitStages.hidden = view.radii.length !== fruits.length || fruits.some(({ image }) => !image.naturalWidth);
  $("save").disabled = !view.recorded;
  preview("current-token", view.current_token);
  preview("next-token", view.next_token);
  preview("play-next-token", view.next_token);
  draw();
}

function accept(state) {
  if (desktopDropAnimation?.commanded && view && state.turn > view.turn) {
    const previousIds = new Set(view.objects.map((object) => object.id));
    const object = state.objects.find((candidate) => !previousIds.has(candidate.id));
    desktopDropAnimation.accepted = true;
    desktopDropAnimation.objectId = object?.id ?? null;
  }
  startMergeEffects(view, state);
  view = state;
  renderState = state;
  renderStateAt = performance.now();
  if (replayFinished() || view.termination_reason) autoReplay = false;
  if (view.replay) {
    const progress = view.replay.index + " / " + view.replay.total + " 결정";
    showNotice(view.replay.error ?? (replayFile + " · " + progress), Boolean(view.replay.error));
  } else if (!view.active) {
    showNotice("");
  }
  update();
}

function flushDeferredDesktopDrop() {
  if (!deferredDesktopDrops.length || pending || view?.active || !ready()) return;
  command("drop", deferredDesktopDrops.shift());
}

async function post(path, body) {
  const headers = { "Content-Type": "application/json" };
  if (session) headers["X-Simulator-Session"] = session;
  const response = await fetch(path, { method: "POST", headers, body: JSON.stringify(body) });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || ("HTTP " + response.status));
  return result;
}

function command(operation, body = {}, success) {
  pending++;
  update();
  queued = queued.then(async () => {
    const result = await post("/api/command", { command: operation, ...body });
    if (operation !== "export") accept(result);
    success?.(result);
  }).catch((error) => {
    paused = true;
    autoReplay = false;
    showNotice(error.message, true);
  }).finally(() => {
    pending--;
    update();
  });
  return queued;
}

function drop() {
  const desktopPlay = isPlayView() && window.innerWidth > 425;
  if (!ready() || ($("drop").disabled && !desktopPlay)) return;
  if (desktopPlay) {
    const now = performance.now();
    if (now < desktopDropReadyAt) return;
    const acceptedIndex = desktopAcceptedDrops++;
    // At this 1 s replay cadence the reference rejects the immediately next
    // click at the tween/schedule boundary and accepts the following click.
    // Keep the local input gate on that same two-second acceptance cadence.
    desktopDropReadyAt = now + 1950;
  }
  paused = false;
  autoReplay = Boolean(view.replay);
  if (isPlayView() && window.innerWidth > 425) {
    document.body.classList.add("desktop-scrolled");
  }
  const body = { action: selected() };
  if (isPlayView() && playHasAim && playAimPosition !== null) {
    body.position = clamp(playAimPosition, view.min_x, view.max_x);
  }
  if (desktopPlay) {
    const position = body.position ?? view.board_width / 2;
    const animation = {
      start: view.board_width / 2,
      position,
      started: performance.now(),
      hold: 10,
      duration: 100,
    };
    desktopDropAnimation = animation;
    desktopPreviewHiddenUntil = animation.started + .58 * 1000;
    if (desktopDropTimer) clearTimeout(desktopDropTimer);
    // Cocos creates the rigid body on touch release.  Keep the visual tween,
    // but do not delay the physics command behind it.
    desktopDropTimer = setTimeout(() => {
      if (desktopDropAnimation !== animation) return;
      animation.commanded = true;
      desktopDropTimer = 0;
      command("drop", {...body, position});
    }, 0);
  } else {
    command("drop", body);
  }
  if (isPlayView()) {
    // Cocos consumes the pointer in its 720-unit input node while the visible
    // game is 430 CSS pixels wide; after a drop the next fruit returns to the
    // centered spawn point until the next pointer move.
    playHasAim = false;
    playAimPosition = null;
  }
}

function manualStep(operation) {
  if ($(operation).disabled) return;
  paused = true;
  autoReplay = false;
  command(operation, { action: selected() });
}

function togglePause() {
  if ($("pause").disabled) return;
  paused = !paused;
  if (view.replay) autoReplay = !paused;
  update();
}

function animate(now) {
  const elapsed = lastFrame ? Math.min(now - lastFrame, 100) : 0;
  lastFrame = now;
  if (paused || !ready()) {
    tickCredit = 0;
  } else if (isPlayView() && window.innerWidth > 425 && deferredDesktopDrops.length && !view.active && !pending) {
    flushDeferredDesktopDrop();
  } else if (view.active) {
    tickCredit = Math.min(24, tickCredit + elapsed * view.physics_hz / 1000);
    // Cocos renders the active game at 60 fps. Keep the browser state cadence
    // at one physics tick per animation frame instead of batching two ticks
    // into a visibly stuttery ~30 fps stream.
    const ticksPerFrame = 1;
    if (!pending && tickCredit >= ticksPerFrame) {
      const ticks = Math.floor(tickCredit);
      tickCredit -= ticks;
      command("advance", { ticks });
    }
  } else {
    tickCredit = 0;
    if (autoReplay && !pending) command("drop");
  }
  draw(now);
  requestAnimationFrame(animate);
}

function aim(event) {
  const desktopPlay = isPlayView() && window.innerWidth > 425;
  if ($("action").disabled && !desktopPlay) return;
  playHasAim = true;
  const { left, scale } = geometry();
  if (scale <= 0) return;
  const local = event.clientX - board.getBoundingClientRect().left;
  const pointerPosition = (local - left) / scale;
  const position = pointerPosition;
  const safeMin = view.min_x + 1e-4;
  const safeMax = view.max_x - 1e-4;
  const fraction = clamp((position - safeMin) / (safeMax - safeMin), 0, 1);
  playAimPosition = clamp(safeMin + fraction * (safeMax - safeMin), safeMin, safeMax);
  $("action").value = Math.round(fraction * (view.action_bins - 1));
  update();
}

$("drop").addEventListener("click", drop);
$("play-help-open").addEventListener("click", () => $("play-help").showModal());
for (const overlay of document.querySelectorAll(".site-overlay")) {
  overlay.addEventListener("click", (event) => { if (event.target === overlay) closeOverlay(overlay); });
  overlay.querySelectorAll("[data-close-overlay]").forEach((button) => button.addEventListener("click", () => closeOverlay(overlay)));
}
$("feedback-open").addEventListener("click", () => openOverlay("feedback-overlay"));
$("leaderboard-open").addEventListener("click", () => openOverlay("leaderboard-overlay"));
$("login-open").addEventListener("click", () => openOverlay("login-overlay"));
$("play-reset").addEventListener("click", () => {
  paused = false;
  autoReplay = false;
  desktopAcceptedDrops = 0;
  desktopDropReadyAt = 0;
  deferredDesktopDrops.length = 0;
  playHasAim = false;
  playAimPosition = null;
  command("reset", { seed: view.seed });
});
$("view-mode").addEventListener("click", () => {
  if (isPlayView()) {
    openOverlay("mystats-overlay");
    return;
  }
  const showTools = isPlayView();
  if (!showTools) paused = false;
  document.body.dataset.view = showTools ? "debug" : "play";
  $("view-mode").setAttribute("aria-label", showTools ? "플레이 화면" : "시뮬레이션 도구");
  $("view-mode").setAttribute("aria-expanded", String(showTools));
  board.setAttribute("aria-label", showTools
    ? "토큰 보드. 투하 위치는 슬라이더나 방향키로 조작할 수 있습니다."
    : "과일 보드. 클릭, 탭 또는 스페이스 키로 과일을 떨어뜨릴 수 있습니다.");
  update();
});
$("pause").addEventListener("click", togglePause);
$("tick").addEventListener("click", () => manualStep("tick"));
$("step").addEventListener("click", () => manualStep("step"));
$("action").addEventListener("input", update);
$("contacts").addEventListener("change", draw);
$("velocity").addEventListener("change", draw);
board.addEventListener("pointerdown", aim);
board.addEventListener("click", (event) => {
  if (!isPlayView()) return;
  aim(event);
  drop();
});
new ResizeObserver(draw).observe(board);

$("reset-form").addEventListener("submit", (event) => {
  event.preventDefault();
  paused = false;
  autoReplay = false;
  deferredDesktopDrops.length = 0;
  playHasAim = false;
  playAimPosition = null;
  command("reset", { seed: $("seed").value.trim() }, () => { $("seed").value = view.seed; });
});
$("load").addEventListener("click", () => $("replay-file").click());
$("replay-file").addEventListener("change", async (event) => {
  const [file] = event.target.files;
  event.target.value = "";
  if (!file) return;
  if (file.size > 2 * 1024 * 1024) {
    showNotice("리플레이 크기는 2 MiB 이하여야 합니다.", true);
    return;
  }
  try {
    const text = await file.text();
    paused = true;
    autoReplay = false;
    command("load", { text }, () => {
      replayFile = file.name;
      $("seed").value = view.seed;
      showNotice(replayFile + " · 0 / " + view.replay.total + " 결정");
    });
  } catch (error) {
    showNotice(error.message, true);
  }
});
$("save").addEventListener("click", () => command("export", {}, ({ text }) => {
  const url = URL.createObjectURL(new Blob([text], { type: "application/jsonl;charset=utf-8" }));
  const download = document.createElement("a");
  download.href = url;
  download.download = "merge-" + view.seed + ".jsonl";
  download.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}));

window.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    document.querySelectorAll(".site-overlay.open").forEach(closeOverlay);
    return;
  }
  if (!view || event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey ||
      $("play-help").open ||
      event.target.closest?.("input:not([type=range]), textarea, select") || event.target.isContentEditable) return;
  const nativeControl = event.target.closest?.("button, input[type=range]");
  if (["ArrowLeft", "ArrowRight"].includes(event.key) && !$("action").disabled) {
    if (event.target === $("action")) return;
    event.preventDefault();
    $("action").value = clamp(selected() + (event.key === "ArrowLeft" ? -1 : 1), 0, view.action_bins - 1);
    update();
  } else if (!event.repeat) {
    if (event.code === "Space" && !nativeControl) { event.preventDefault(); drop(); }
    if (!isPlayView()) {
      if (event.code === "Period") manualStep("tick");
      if (event.key === "Enter" && !nativeControl) manualStep("step");
      if (event.key.toLowerCase() === "p") togglePause();
    }
    if (event.key.toLowerCase() === "r") {
      paused = Boolean(view.replay);
      autoReplay = false;
      command("rewind", {}, () => { $("seed").value = view.seed; });
    }
  }
});

function openingSequenceFromUrl() {
  const value = new URLSearchParams(window.location.search).get("opening_sequence");
  if (!value) return null;
  const sequence = value.split(",").map(Number);
  return sequence.length && sequence.every((token) => Number.isInteger(token) && token >= 0 && token <= 10)
    ? sequence : null;
}

const openingSequence = openingSequenceFromUrl();
post("/api/session", openingSequence ? { opening_sequence: openingSequence } : {}).then(({ session: id, state }) => {
  session = id;
  $("seed").value = state.seed;
  $("action").value = Math.floor(state.action_bins / 2);
  for (const button of ["reset", "load"]) $(button).disabled = false;
  $("connection").textContent = "로컬 연결";
  $("connection").classList.add("live");
  accept(state);
  requestAnimationFrame(animate);
}).catch((error) => {
  $("connection").textContent = "연결 실패";
  $("connection").classList.add("offline");
  $("run-status").textContent = "연결 실패";
  showNotice(error.message, true);
});
