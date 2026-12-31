// The positions are shared by the rendered buttons and the DOM controls that
// provide keyboard focus, screen-reader labels and touch hit-testing.
const pause = [98.28, -52.92, -204.12].map((y, i) => ({
  label: ["게임에 돌아가기", "재도전", "타이틀 화면으로"][i],
  x: 960, y: 540 - y, w: 525 * 0.864, h: 135 * 0.864, size: 45 * 0.864
}));
const result = [-667, -320, 27].map((x, i) => ({
  label: ["재도전", "내 점수", "타이틀 화면으로"][i],
  x: 960 + x * 1.08, y: 540 + 415 * 1.08, w: 341.25 * 1.08, h: 104.52 * 1.08, size: 35.2 * 1.08 * 1.2
}));
const confirm = [
  {label: "예", x: 735, y: 680, w: 405, h: 108, size: 38},
  {label: "아니오", x: 1185, y: 680, w: 405, h: 108, size: 38}
];
export const rankLabels = ["오늘의 득점 순위", "월간 득점 순위", "종합 득점 순위"];
export const dialogs = {
  pause: {title: "정지", buttons: pause},
  result: {title: "게임 종료", buttons: result},
  retry: {title: "게임을 다시 시작하시겠습니까?", buttons: confirm},
  quit: {title: "그만두시겠습니까?", buttons: confirm},
  title: {title: "수박 게임", buttons: [
    {label: "1인 플레이", x: 960, y: 681, w: 420, h: 108, size: 38}
  ]}
};

const linear = (...rgb) => rgb.map(v => v <= 10 ? v / 3294.6 : ((v / 255 + 0.055) / 1.055) ** 2.4);
const ink = linear(140, 94, 59);
const outlines = [linear(147, 147, 147), linear(155, 106, 1)];
const rankColors = [linear(237, 154, 10), linear(109, 137, 172), linear(188, 124, 75)];
export const resultArrows = [-1, 1].map(direction => ({
  x: 960 + (543 + direction * 230) * 1.08, y: 540 + (195 - 95) * 1.08, direction
}));

export function localScores(stored, day, page) {
  const prefix = day.slice(0, [10, 7, 0][page]);
  return stored.filter(row => row.day.startsWith(prefix)).map(row => row.score).sort((a, b) => b - a);
}

// Decide the result before inserting this score. An existing equal score
// keeps its place, so the target below the podium is third place plus one.
export function resultRanks(stored, day, score) {
  const pages = rankLabels.map((_, i) => localScores(stored, day, i));
  const places = pages.map(scores => scores.filter(n => n >= score).length + 1);
  return {places, remaining: places[0] > 3 ? pages[0][2] - score + 1 : 0};
}

// A Unity sliced Image stretches only the middle column and row. Each
// patch still samples the full sprite, including its original edge pixels.
function sliced(target, name, x, y, w, h, border, scale = 1) {
  const [l, t, r, b] = border;
  const {width, height} = target.assets.textures[name];
  const u = [0, l, width - r, width], v = [0, t, height - b, height];
  const dx = [x - w / 2, x - w / 2 + l * scale, x + w / 2 - r * scale, x + w / 2];
  const dy = [y - h / 2, y - h / 2 + t * scale, y + h / 2 - b * scale, y + h / 2];
  for (let j = 0; j < 3; ++j) {
    if (v[j + 1] === v[j]) continue;
    const sy = (dy[j + 1] - dy[j]) / (v[j + 1] - v[j]);
    target.t = Math.round(dy[j] * target.scale);
    target.b = Math.round(dy[j + 1] * target.scale);
    for (let i = 0; i < 3; ++i) {
      if (u[i + 1] === u[i]) continue;
      target.l = Math.round(dx[i] * target.scale);
      target.r = Math.round(dx[i + 1] * target.scale);
      const sx = (dx[i + 1] - dx[i]) / (u[i + 1] - u[i]);
      target.sprite(name, dx[i] + (width / 2 - u[i]) * sx, dy[j] + (height / 2 - v[j]) * sy, sx, sy);
    }
  }
  target.clip();
}

function text(target, label, x, y, size) {
  target.text("RocknrollOutlineKo", label, x, y, size,
              {outline: ink, stroke: 0.2, dilate: 0.2, padding: 4.85});
}

function resultBook(target, state, ui, preview) {
  const unit = 1.08, x = 960 + 530 * unit;
  const {places, remaining} = ui.result;
  target.sprite("menu_result_background", 960, 540);
  if (remaining) {
    target.sprite("menu_result_gameover_poppy", 960 - 622 * unit, 540 - 305 * unit, 0.6 * unit);
    text(target, dialogs.result.title, 960 - 276 * unit, 540 - 308 * unit, 80 * unit);
    target.text("RocknrollKo", remaining + "점이 남았습니다", x, 540 - 52 * unit, 33 * unit, {rgb: ink});
  } else {
    target.sprite("menu_result_rankin_trophy", 960 - 684 * unit, 540 - 300 * unit);
    text(target, "\\축하합니다/", 960 - 298 * unit, 540 - 360 * unit, 31.4 * unit);
    text(target, "순위권에 진입했습니다!", 960 - 273 * unit, 540 - 287 * unit, 75 * unit);
    const ranks = ["총계", "월별", "오늘"].flatMap((label, i) =>
      places[2 - i] <= 3 ? [label + "의 " + places[2 - i] + "위"] : []);
    target.text("RocknrollKo", "내 점수", x, 540 - 58 * unit, 25 * unit, {rgb: ink});
    target.text("RocknrollKo", ranks.join("   "), x, 540 - 21 * unit, 25 * unit, {rgb: ink});
  }
  // A thumbnail of the player's actual final board, recomputed on resize.
  target.sprite(preview, 960 - 340 * unit, 540 + 24 * unit, 831 * unit / preview.width, 467 * unit / preview.height);
  target.sprite("menu_result_score_label_background", x, 540 - 345 * unit);
  text(target, "획득 점수", x, 540 - 366.6 * unit, 60 * unit);
  target.text("ResultScore", state.score, 960 + 540 * unit, 540 - 152 * unit, 100 * unit,
              {rgb: linear(255, 211, 56), outline: ink, stroke: .22, padding: 4, spacing: -5});
  const cx = 960 + 543 * unit, cy = 540 + 195 * unit;
  target.sprite("menu_result_score_ranking_background", cx, cy);
  target.text("RocknrollKo", "내 점수", cx, cy - 130 * unit, 30 * unit, {rgb: linear(177, 71, 36)});
  target.text("RocknrollKo", rankLabels[ui.page], cx, cy - 94 * unit, 30.5 * unit, {rgb: linear(172, 109, 9)});
  for (const [i, name] of ["Gold", "Silver", "Bronze"].entries()) {
    const y = cy - [33.4, -39, -110.3][i] * unit;
    target.sprite(name + "Badge", cx - 132 * unit, y);
    target.text("RocknrollJa", String(ui.previous[i] ?? "-----"), cx + 160 * unit, y,
                45 * unit, {align: "right", rgb: rankColors[i]});
    target.sprite(i === ui.page ? "PageIndicatorActive" : "PageIndicatorInactive",
                  cx + (i - 1) * 36 * unit, cy + 175 * unit);
  }
  for (const arrow of resultArrows) {
    const key = arrow.direction === -1 ? "LTriggerOutlineKeyboard" : "RTriggerOutlineKeyboard";
    target.sprite(key, arrow.x, arrow.y, 0.5 * unit);
  }
}

export function dialogBackground(target, state, ui, preview) {
  const {title} = dialogs[ui.dialog];
  if (ui.dialog === "title") {
    target.sprite("title_background", 960, 540, 1);
    return;
  }
  target.rectangle(960, 540, 1920, 1080, [0, 0, 0], 140 / 255);
  if (ui.dialog === "result") {
    resultBook(target, state, ui, preview);
  } else if (ui.dialog === "pause") {
    sliced(target, "LabeledDialogBackground", 960, 540, 640, 800, [300, 180, 300, 180]);
    text(target, title, 960, 214, 55);
  } else {
    sliced(target, "DialogBackground", 960, 540, 1000, 580, [120, 120, 120, 120]);
    target.text("RocknrollKo", title, 960, 468, 45, {rgb: ink});
  }
}

export function dialogButtons(target, ui) {
  dialogs[ui.dialog].buttons.forEach(({label, x, y, w, h, size}, i) => {
    const selected = i === ui.selected;
    const name = selected ? "MenuYellowButton" : "MenuGrayButton";
    const image = target.assets.textures[name];
    if (ui.dialog === "pause" && selected) {
      sliced(target, name, x, y, w, h, [64, 55, 64, 70], 0.864);
    } else {
      target.sprite(name, x, y, w / image.width, h / image.height);
    }
    const zoom = ui.dialog === "pause" && i > 0 ? 1.2 : 1;
    target.text(selected ? "MenuButtonYellowKo" : "MenuButtonNonSelectedKo", label,
                x, y - (ui.dialog === "pause" ? 6.912 : ui.dialog === "result" ? 8.64 : 8), size * zoom,
                {outline: outlines[Number(selected)], stroke: .22, dilate: .22, padding: 5.21});
  });
}
