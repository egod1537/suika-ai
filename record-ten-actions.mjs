import {mkdir, rm, writeFile} from "node:fs/promises";

const root = process.env.SUIKA_COMPARE_ROOT ??
  (process.platform === "win32"
    ? "C:/Users/egod1/AppData/Local/Temp/suika-compare-ten-actions"
    : "/tmp/suika-compare-ten-actions");
const dirs = {
  target: `${root}/target-frames`,
  local: `${root}/local-frames`,
};
const fruits = [
  "cherry", "grape", "strawberry", "orange", "apple", "lemon", "pear",
  "peach", "pineapple", "melon", "watermelon",
];
const targetAssetTypes = {
  ad: 0,
  "0c": 1,
  d0: 2,
  "74": 3,
  "13": 4,
  "03": 5,
  "66": 6,
};

await rm(root, {recursive: true, force: true});
await Promise.all(Object.values(dirs).map((dir) => mkdir(dir, {recursive: true})));

async function findPage(port, url) {
  const pages = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  const candidates = pages.filter((item) => item.type === "page" &&
    (item.url === url || item.url.startsWith(url)));
  const page = candidates.at(-1);
  if (!page) throw new Error(`page not found on ${port}: ${url}`);
  return page;
}

async function connect(page) {
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0;
  const pending = new Map();
  ws.onmessage = (event) => {
    const message = JSON.parse(event.data);
    if (message.id && pending.has(message.id)) {
      const resolve = pending.get(message.id);
      pending.delete(message.id);
      if (message.error) resolve(Promise.reject(new Error(JSON.stringify(message.error))));
      else resolve(message);
    }
  };
  await new Promise((resolve) => ws.addEventListener("open", resolve, {once: true}));
  const command = (method, params = {}) => new Promise((resolve, reject) => {
    const requestId = ++id;
    pending.set(requestId, (value) => {
      if (value instanceof Promise) value.catch(reject);
      else resolve(value);
    });
    ws.send(JSON.stringify({id: requestId, method, params}));
  });
  return {ws, command};
}

async function sleep(ms) { await new Promise((resolve) => setTimeout(resolve, ms)); }

const actionPattern = [110, 460, 360, 420, 180, 300, 480, 250, 390, 140];
const actionCount = Number(process.env.SUIKA_ACTION_COUNT ?? 10);
const actionInterval = Number(process.env.SUIKA_ACTION_INTERVAL_MS ?? 2000);
if (!Number.isInteger(actionCount) || actionCount < 1 ||
    !Number.isFinite(actionInterval) || actionInterval < 250) {
  throw new Error("invalid SUIKA_ACTION_COUNT / SUIKA_ACTION_INTERVAL_MS");
}
const actions = Array.from({length: actionCount}, (_, index) => ({
  at_ms: 800 + index * actionInterval,
  x: actionPattern[index % actionPattern.length],
  y: 250,
}));

const target = await connect(await findPage(9224, "https://suikagame.com/"));
const local = await connect(await findPage(9223, "http://127.0.0.1:8778/"));

async function setup(browser, url) {
  await browser.command("Page.bringToFront");
  await browser.command("Page.enable");
  await browser.command("Runtime.enable");
  await browser.command("Emulation.setDeviceMetricsOverride", {
    width: 576, height: 800, deviceScaleFactor: 1, mobile: false,
  });
  await browser.command("Emulation.setScrollbarsHidden", {hidden: true});
  await browser.command("Page.navigate", {url});
  await sleep(4500);
  await browser.command("Runtime.evaluate", {
    expression: `(() => {
      document.documentElement.style.overflow='hidden';
      document.body.style.overflow='hidden';
      document.documentElement.scrollTop=0;
      document.body.scrollTop=0;
      window.scrollTo(0, 0);
      const mute = () => {
        document.querySelectorAll('audio,video').forEach((media) => {
          media.muted = true;
          media.volume = 0;
          media.pause();
        });
        if (typeof cc !== 'undefined' && cc.audioEngine) {
          const engine = cc.audioEngine;
          engine.stopAll?.();
          engine.setMusicVolume?.(0);
          engine.setEffectsVolume?.(0);
          engine.setVolume?.(0);
          if (!engine.__codexAudioMuted) {
            engine.__codexAudioMuted = true;
            engine.playEffect = () => null;
            engine.playMusic = () => null;
          }
        }
      };
      clearInterval(window.__codexMuteTimer);
      mute();
      window.__codexMuteTimer = setInterval(mute, 50);
    })()`,
  });
}

async function record(browser, url, name) {
  await setup(browser, url);
  const frames = [];
  const onMessage = (event) => {
    const message = JSON.parse(event.data);
    if (message.method !== "Page.screencastFrame") return;
    frames.push({timestamp: message.params.metadata.timestamp ?? null, data: message.params.data});
    browser.command("Page.screencastFrameAck", {sessionId: message.params.sessionId});
  };
  browser.ws.addEventListener("message", onMessage);
  await browser.command("Page.startScreencast", {
    format: "png", quality: 100, maxWidth: 576, maxHeight: 800, everyNthFrame: 1,
  });

  const started = performance.now();
  const trace = [];
  const states = [];
  const readReadyFruit = async () => {
    const response = await browser.command("Runtime.evaluate", {
      returnByValue: true,
      expression: `JSON.stringify((() => {
        if (typeof cc !== "undefined") {
          const gameFunction = cc.find("Canvas/gameManager")?._components
            ?.find((component) => component.__classname__ === "GameFunction");
          const fruit = gameFunction?.targetFruit;
          return {
            ready: Boolean(fruit),
            type: fruit?.getComponent("fruitData")?.fruitNumber ?? null,
          };
        }
        return {ready: Boolean(view?.active === false && view?.can_drop), type: view?.current_token ?? null};
      })())`,
    });
    return JSON.parse(response.result?.result?.value ?? "null");
  };
  for (const action of actions) {
    const wait = action.at_ms - (performance.now() - started);
    if (wait > 0) await sleep(wait);
    await browser.command("Input.dispatchMouseEvent", {
      type: "mouseMoved", x: action.x, y: action.y, button: "none",
    });
    await sleep(80);
    const beforeInput = await readReadyFruit();
    await browser.command("Input.dispatchMouseEvent", {
      type: "mousePressed", x: action.x, y: action.y, button: "left", clickCount: 1,
    });
    await browser.command("Input.dispatchMouseEvent", {
      type: "mouseReleased", x: action.x, y: action.y, button: "left", clickCount: 1,
    });
    const afterInput = await readReadyFruit();
    const accepted = name === "target"
      ? Boolean(beforeInput?.ready && !afterInput?.ready)
      : null;
    trace.push({...action, sent_ms: Math.round(performance.now() - started)});
    const result = await browser.command("Runtime.evaluate", {
      returnByValue: true,
      expression: `(() => {
        const nextImage = document.querySelector("#NextFruits img, .next-item img");
        const files = ${JSON.stringify(fruits)};
        const nextSrc = nextImage?.src ?? null;
        const assetTypes = ${JSON.stringify(targetAssetTypes)};
        const assetCode = nextSrc?.match(/raw-assets\\/([0-9a-f]{2})\\//)?.[1];
        const nextType = assetCode && assetCode in assetTypes ? assetTypes[assetCode] : null;
        const canvas = typeof cc === "undefined" ? null : cc.find("Canvas");
        const line = !canvas ? [] : canvas
          .getComponentsInChildren(cc.Sprite)
          .filter((sprite) => sprite.node?.parent?.name === "lineNode")
          .map((sprite) => ({frame:sprite.spriteFrame?.name ?? null, size:[sprite.node.width,sprite.node.height]}));
        return {
          turn:document.body.dataset.simTurn,
          active:document.body.dataset.simActive,
          current:document.body.dataset.simCurrent,
          next:document.body.dataset.simNext,
          totalTicks:typeof view === "undefined" ? null : view.total_ticks,
          pending:typeof pending === "undefined" ? null : pending,
          deferred:typeof deferredDesktopDrops === "undefined" ? null : deferredDesktopDrops.length,
          dropDisabled:document.querySelector("#drop")?.disabled ?? null,
          notice:document.querySelector("#notice")?.textContent ?? "",
          nextSrc,
          nextType,
          line,
        };
      })()`,
    });
    const state = result.result?.result?.value ?? null;
    if (state) {
      state.accepted = accepted;
      state.inputType = beforeInput?.type ?? null;
      state.inputReady = Boolean(beforeInput?.ready);
    }
    states.push(state);
    console.log(JSON.stringify({name, action: trace.at(-1).sent_ms, state}));
  }
  await sleep(2800);
  await browser.command("Page.stopScreencast");
  await sleep(100);
  browser.ws.removeEventListener("message", onMessage);
  const firstTimestamp = frames.find(({timestamp}) => timestamp !== null)?.timestamp ?? 0;
  return {
    trace,
    states,
    frames: frames.map(({timestamp, data}) => ({timestamp: timestamp === null ? null : timestamp - firstTimestamp, data})),
  };
}

// The public game chooses future fruits randomly. Capture one real target run,
// then replay its observed next-fruit stream in the local session so the pixel
// comparison measures physics, layout, and rendering rather than two RNG draws.
const targetRun = await record(target, "https://suikagame.com/", "target");
const acceptedTypes = targetRun.states
  .filter((state) => state?.accepted && Number.isInteger(state.inputType))
  .map((state) => state.inputType);
if (acceptedTypes.length < 2) {
  throw new Error(`could not observe accepted target drops: ${JSON.stringify(targetRun.states)}`);
}
// The simulator's first `next` value is token[0], and each subsequent turn
// reads token[turn].  Feed the complete accepted stream so the local current
// and next fruits have the same order as the target from the first drop.
const observedOpeningSequence = acceptedTypes.slice();
const fallbackToken = acceptedTypes.at(-1) ?? 0;
const openingSequence = observedOpeningSequence.slice();
while (openingSequence.length < actions.length) openingSequence.push(fallbackToken);
if (openingSequence.length !== actions.length || openingSequence.some((type) => !Number.isInteger(type))) {
  throw new Error(`could not read target opening sequence: ${JSON.stringify(observedOpeningSequence)}`);
}
console.log(JSON.stringify({acceptedTypes, acceptedCount: acceptedTypes.length, openingSequence}));

const localUrl = `http://127.0.0.1:8778/?opening_sequence=${openingSequence.join(",")}`;
const localRun = await record(local, localUrl, "local");

for (const [name, run] of Object.entries({target: targetRun, local: localRun})) {
  await Promise.all(run.frames.map(({data}, index) => writeFile(
    `${dirs[name]}/frame-${String(index).padStart(5, "0")}.png`,
    Buffer.from(data, "base64"),
  )));
}
await writeFile(`${root}/input-trace.json`, JSON.stringify({
  viewport: {width: 576, height: 800, deviceScaleFactor: 1},
  actions: targetRun.trace,
  localActions: localRun.trace,
  openingSequence,
  frames: {
    target: targetRun.frames.map(({timestamp}) => ({timestamp})),
    local: localRun.frames.map(({timestamp}) => ({timestamp})),
  },
}, null, 2));
target.ws.close();
local.ws.close();
console.log(JSON.stringify({
  actions: actions.length,
  openingSequence,
  targetFrames: targetRun.frames.length,
  localFrames: localRun.frames.length,
  root,
}));
