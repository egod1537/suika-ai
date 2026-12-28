import {mkdir, rm, writeFile} from "node:fs/promises";

const root = "C:/Users/egod1/AppData/Local/Temp/suika-compare-ten-actions";
const dirs = {
  target: `${root}/target-frames`,
  local: `${root}/local-frames`,
};
await rm(root, {recursive: true, force: true});
await Promise.all(Object.values(dirs).map((dir) => mkdir(dir, {recursive: true})));

async function findPage(port, url) {
  const pages = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  const page = pages.find((item) => item.type === "page" && item.url === url);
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

const target = await connect(await findPage(9224, "https://suikagame.com/"));
const local = await connect(await findPage(9223, "http://127.0.0.1:8778/"));
const browsers = [target, local];
const captures = {target: [], local: []};
const names = new Map([[target, "target"], [local, "local"]]);

for (const browser of browsers) {
  await browser.command("Page.enable");
  await browser.command("Runtime.enable");
  await browser.command("Emulation.setDeviceMetricsOverride", {width: 576, height: 800, deviceScaleFactor: 1, mobile: false});
  await browser.command("Emulation.setScrollbarsHidden", {hidden: true});
  await browser.command("Page.navigate", {url: browser === target ? "https://suikagame.com/" : "http://127.0.0.1:8778/"});
}
await new Promise((resolve) => setTimeout(resolve, 4500));
for (const browser of browsers) {
  await browser.command("Runtime.evaluate", {expression: "document.documentElement.style.overflow='hidden'; document.body.style.overflow='hidden'; document.documentElement.scrollTop=0; document.body.scrollTop=0; window.scrollTo(0, 0)"});
}

for (const browser of browsers) {
  const name = names.get(browser);
  browser.ws.addEventListener("message", (event) => {
    const message = JSON.parse(event.data);
    if (message.method !== "Page.screencastFrame") return;
    captures[name].push({
      timestamp: message.params.metadata.timestamp ?? null,
      data: message.params.data,
    });
    browser.command("Page.screencastFrameAck", {sessionId: message.params.sessionId});
  });
  await browser.command("Page.startScreencast", {
    format: "png",
    quality: 100,
    maxWidth: 576,
    maxHeight: 800,
    everyNthFrame: 1,
  });
}

async function sleep(ms) { await new Promise((resolve) => setTimeout(resolve, ms)); }
async function dispatch(type, x, y, button = "none") {
  await Promise.all(browsers.map((browser) => browser.command("Input.dispatchMouseEvent", {
    type, x, y, button, clickCount: 1,
  })));
}

const actions = [
  {at_ms: 800, x: 110, y: 250},
  {at_ms: 2800, x: 460, y: 250},
  {at_ms: 4800, x: 360, y: 250},
  {at_ms: 6800, x: 420, y: 250},
  {at_ms: 8800, x: 180, y: 250},
  {at_ms: 10800, x: 300, y: 250},
  {at_ms: 12800, x: 480, y: 250},
  {at_ms: 14800, x: 250, y: 250},
  {at_ms: 16800, x: 390, y: 250},
  {at_ms: 18800, x: 140, y: 250},
];
const started = performance.now();
for (const action of actions) {
  const wait = action.at_ms - (performance.now() - started);
  if (wait > 0) await sleep(wait);
  await dispatch("mouseMoved", action.x, action.y);
  await sleep(80);
  await dispatch("mousePressed", action.x, action.y, "left");
  await dispatch("mouseReleased", action.x, action.y, "left");
  action.sent_ms = Math.round(performance.now() - started);
  const states = await Promise.all(browsers.map(async (browser) => {
    const result = await browser.command("Runtime.evaluate", {
      returnByValue: true,
      expression: `(() => {
        const nextImage = document.querySelector("#NextFruits img, .next-item img");
        const line = typeof cc === "undefined" ? [] : cc.find("Canvas")
          .getComponentsInChildren(cc.Sprite)
          .filter((sprite) => sprite.node?.parent?.name === "lineNode")
          .map((sprite) => ({frame:sprite.spriteFrame?.name ?? null, size:[sprite.node.width,sprite.node.height]}));
        return {
          turn:document.body.dataset.simTurn,
          active:document.body.dataset.simActive,
          current:document.body.dataset.simCurrent,
          next:document.body.dataset.simNext,
          nextSrc:nextImage?.src ?? null,
          line,
        };
      })()`,
    });
    return result.result?.result?.value ?? null;
  }));
  console.log(JSON.stringify({action: actions.length && action.sent_ms, target: states[0], local: states[1]}));
}
await sleep(2800);

for (const browser of browsers) await browser.command("Page.stopScreencast");
for (const [name, frames] of Object.entries(captures)) {
  await Promise.all(frames.map((frame, index) => writeFile(
    `${dirs[name]}/frame-${String(index).padStart(5, "0")}.png`,
    Buffer.from(frame.data, "base64"),
  )));
}
await writeFile(`${root}/input-trace.json`, JSON.stringify({
  viewport: {width: 576, height: 800, deviceScaleFactor: 1},
  actions,
  frames: Object.fromEntries(Object.entries(captures).map(([name, frames]) => [name, frames.map(({timestamp}) => ({timestamp}))])),
}, null, 2));
for (const browser of browsers) browser.ws.close();
console.log(JSON.stringify({actions: actions.length, targetFrames: captures.target.length, localFrames: captures.local.length, root}));
