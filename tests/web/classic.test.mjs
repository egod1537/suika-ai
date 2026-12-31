import {strict as assert} from "node:assert";
import {test} from "node:test";
import {readFile} from "node:fs/promises";

import {Motion, NextPanel, mergeSprites} from "../../python/merge_sim/web_assets/classic-motion.js";
import {CommandQueue} from "../../python/merge_sim/web_assets/classic-transport.js";
import {openingSprites, sampleCurve} from "../../python/merge_sim/web_assets/classic-effects.js";
import {Colors, Surface} from "../../python/merge_sim/web_assets/classic-raster.js";
import {decodeBlocks} from "../../python/merge_sim/web_assets/classic-assets.js";
import {dialogs, dialogBackground, dialogButtons, localScores, rankLabels, resultRanks}
  from "../../python/merge_sim/web_assets/classic-dialog.js";

function pose(tick, id = 1, turn = 1) {
  return {physics_hz: 50, total_ticks: tick, turn, score: "0", can_drop: false,
          objects: [{id, type: 0, x: 3, y: 8 - 0.004 * tick * (tick + 1), angle: 0}]};
}

test("a worker receives one command at a time and a failed drop is never retried", async () => {
  const calls = [];
  let finishFrame;
  const queue = new CommandQueue(async command => {
    calls.push(command);
    if (command === "frame") return new Promise(resolve => { finishFrame = resolve; });
    if (command === "drop") throw Error("rejected drop");
    return command;
  });
  const frame = queue.submit("frame");
  const drop = queue.submit("drop");
  const reset = queue.submit("reset");
  assert.deepEqual(calls, ["frame"]);
  finishFrame(12);
  assert.equal(await frame, 12);
  await assert.rejects(drop, /rejected drop/);
  await queue.idle();
  assert.equal(await reset, "reset");
  assert.deepEqual(calls, ["frame", "drop", "reset"]);
  const aim = queue.submit("aim");
  assert.equal(calls.at(-1), "aim");
  await aim;
});

for (const hz of [60, 90, 120, 144, 165, 240]) {
  test(`smooth falling at ${hz} Hz with an asynchronous 50 Hz source`, () => {
    let state = pose(0);
    const motion = new Motion();
    motion.reset(state);
    let last = 8, total = 0;
    for (let i = 1; i <= hz * 0.8; ++i) {
      const count = motion.step(1 / hz, state);
      const view = motion.sample();
      const now = i / hz * 50 - 1.5;
      assert.equal(view.objects.length, 1);
      if (now > 0) {
        assert.ok(view.objects[0].y < last);
        assert.ok(Math.abs(view.total_ticks - now) < 1e-10);
        assert.ok(view.objects[0].y >= state.objects[0].y);
      }
      last = view.objects[0].y;
      // Emulate delivery between this animation frame and the next one.
      if (count) {
        total += count;
        state = pose(total);
        motion.receive(state);
      }
    }
    assert.ok(total >= 39 && total <= 41);
    assert.ok(motion.frames.length <= 8);
  });
}

test("rotation takes the shortest way across pi and interpolation never predicts", () => {
  const a = pose(0), b = pose(4), motion = new Motion();
  a.objects[0].angle = Math.PI - .1;
  b.objects[0].angle = .1 - Math.PI;
  motion.reset(a);
  motion.receive(b);
  motion.step(.07, b);
  const view = motion.sample();
  assert.ok(Math.abs(view.objects[0].angle - Math.PI) < 1e-6);
  assert.equal(a.objects[0].angle, Math.PI - .1);
  assert.equal(motion.step(1, b), 17);
  assert.equal(motion.sample(), b);
  motion.receive(pose(4, 9, 2));
  assert.equal(motion.sample().objects[0].id, 9);
  motion.receive(a);
  assert.equal(motion.sample(), a);
});

test("the parents stop at contact and fade without drifting to the merged fruit", () => {
  const before = pose(20), after = pose(22, 3);
  const a = before.objects[0], b = {...a, x: 4, id: 2};
  before.objects.push(b);
  after.objects[0].type = 1;
  after.objects[0].x = 3.5;
  after.eliminating = [{tick: 22, result: 3, first: {...a, x: 3.1}, second: {...b, x: 3.9}}];
  const motion = new Motion();
  motion.reset(before);
  motion.receive(after);
  motion.step(.05, after);
  const frame = motion.sample();
  assert.deepEqual(frame.objects.map(o => o.x), [3.05, 3.95]);
  assert.deepEqual(mergeSprites(after).objects.map(o => o.id), [1, 2]);
  const mix = mergeSprites({...after, total_ticks: 23});
  assert.deepEqual(mix.objects.map(o => o.id), [1, 2, 3]);
  assert.ok(Math.abs(mix.objects[0].mask - .51) < 1e-6);
  assert.deepEqual(mergeSprites({...after, total_ticks: 26}).objects, after.objects);
  assert.equal(a.x, 3);
});

test("NEXT changes on the frame after first contact, once per presented tick", () => {
  const panel = new NextPanel();
  const falling = {...pose(44), next_token: 1};
  const landed = {...pose(45), next_token: 2, can_drop: true, show_preview: true};
  panel.reset();
  assert.equal(panel.observe(falling), 1);
  assert.equal(panel.observe(landed), 1);
  assert.equal(panel.observe(landed), 1);
  assert.equal(panel.observe({...landed, total_ticks: 46}), 2);
  assert.equal(panel.shiver(landed), null);
  assert.ok(panel.shiver({...landed, total_ticks: 47}) > 0);
  const seconds = landed.total_ticks / landed.physics_hz;
  assert.ok(panel.shiver(landed, seconds + .187) < panel.shiver(landed, seconds + .18));
  assert.equal(panel.shiver({...landed, total_ticks: 60}), null);
  panel.reset();
  assert.equal(panel.shiver(landed), null);
});

test("the three local ranking periods keep existing ties ahead of the new score", () => {
  const day = "2026-12-31";
  const rows = [{day, score: 30}, {day, score: 32}, {day, score: 14},
                {day: "2026-12-26", score: 50}, {day: "2026-11-30", score: 83}];
  assert.deepEqual(localScores(rows, day, 0), [32, 30, 14]);
  assert.deepEqual(localScores(rows, day, 1), [50, 32, 30, 14]);
  assert.deepEqual(localScores(rows, day, 2), [83, 50, 32, 30, 14]);
  assert.deepEqual(resultRanks(rows, day, 14), {places: [4, 5, 6], remaining: 1});
  assert.deepEqual(resultRanks(rows, day, 33), {places: [1, 2, 3], remaining: 0});
});

test("dialog buttons, rank pages and both game endings have complete Korean glyphs", async () => {
  const file = new URL("../../python/merge_sim/web_assets/classic/sprites.json", import.meta.url);
  const {fonts, files} = JSON.parse(await readFile(file, "utf8"));
  const textures = Object.fromEntries(Object.keys(files).filter(name => name.endsWith(".png"))
    .map(name => [name.slice(0, -4), {width: 640, height: 800}]));
  const target = {
    scale: 1, assets: {textures}, clip() {}, rectangle() {},
    sprite(name) { if (typeof name === "string") assert.ok(textures[name], name); },
    text(font, label) {
      for (const ch of label) assert.ok(fonts[font].glyphs[ch], font + " lacks " + ch + " in " + label);
    }
  };
  for (const title of rankLabels) target.text("RocknrollOutlineKo", title);
  for (const [dialog, menu] of Object.entries(dialogs)) {
    const ui = {dialog, previous: [22, 18], page: 0};
    for (let i = 0; i < menu.buttons.length; ++i) dialogButtons(target, {...ui, selected: i});
    for (const remaining of [0, 6]) {
      ui.result = {places: [1, 2, 3], remaining};
      for (ui.page = 0; ui.page < 3; ui.page++) {
        dialogBackground(target, {score: "23"}, ui, {width: 1920, height: 1080});
      }
    }
  }
});

test("opening clips retain stepped toggles, Hermite motion and mirrored curtains", async () => {
  const file = new URL("../../python/merge_sim/web_assets/classic/sprites.json", import.meta.url);
  const manifest = JSON.parse(await readFile(file, "utf8"));
  const [first, second] = manifest.opening;
  assert.ok(Math.abs(first.length + second.length - 136 / 60) < 1e-6);
  assert.equal(sampleCurve([[0, 1, 0, null], [1, 2, 0, 0]], .8), 1);
  assert.equal(sampleCurve([[0, 0, 0, 0], [1, 1, 0, 0]], .25), .15625);
  const ready = openingSprites(manifest, 1);
  const curtains = ready.filter(s => s.name.includes("cloth"));
  assert.deepEqual(curtains.map(s => Math.sign(s.triangles[0].ux)), [1, -1]);
  assert.equal(curtains[0].triangles.length, 2);
  assert.equal(curtains[0].triangles[0].x1, 959.99267578125);
  assert.equal(curtains[0].triangles[0].y1, 1080);
  const cherry = ready.find(s => s.name.endsWith("_cherry"));
  assert.equal(cherry.triangles.length, 39);
  assert.equal(ready.length, 14);
  assert.ok(ready.at(-1).name.endsWith("_ready"));
  const flash = openingSprites(manifest, first.length + 1.42);
  assert.equal(flash.filter(s => s.name.endsWith("_go")).length, 3);
  const fade = openingSprites(manifest, first.length + 1.7);
  assert.ok(fade.at(-1).opacity > 0 && fade.at(-1).opacity < 1);
});

test("the transparent camera composites straight alpha, clips and mirrors a sprite", () => {
  const colors = new Colors({mesa: false});
  const pixels = new Uint8Array(4 * 1920);
  const camera = new Surface(1920, 1, {}, colors, "rgba", pixels);
  const sprite = {width: 2, height: 1, data: new Uint8Array([255,0,0,255, 0,255,0,128])};
  camera.sprite(sprite, 1, .5, -1, 1);
  assert.deepEqual([...pixels.slice(0, 8)], [0,188,0,128,255,0,0,255]);
  camera.clip([0, 0, 1, 1]);
  camera.sprite(sprite, 1, .5, 1, 1);
  assert.deepEqual([...pixels.slice(0, 8)], [255,0,0,255,255,0,0,255]);
});

test("BC3 reads both index groups, alpha modes and the four-color palette", () => {
  const bytes = new Uint8Array(16);
  // Each half has eight 3-bit indices. Put the second half in reverse order.
  const sequence = Array.from({length: 16}, (_, i) => i < 8 ? i : 15 - i);
  sequence.forEach((v, i) => {
    const shift = i * 3, offset = 2 + (shift >> 3);
    bytes[offset] |= v << (shift & 7);
    bytes[offset + 1] |= v >> (8 - (shift & 7));
  });
  bytes[10] = bytes[11] = 255;
  bytes.fill(0xe4, 12);
  for (const expected of [[0,255,50,101,152,203,0,255], [255,0,219,183,146,110,73,37]]) {
    bytes.set(expected.slice(0, 2));
    const {data} = decodeBlocks(bytes.buffer, 4, 4, true, true);
    sequence.forEach((value, index) => {
      const x = index % 4, y = 3 - Math.floor(index / 4);
      const p = (y * 4 + x) * 4;
      assert.equal(data[p], [0, 255, 84, 169][x]);
      assert.equal(data[p + 3], expected[value]);
    });
  }
  assert.throws(() => decodeBlocks(bytes.buffer, 8, 4, true, true));
});
