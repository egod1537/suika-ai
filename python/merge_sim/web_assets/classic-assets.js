// Classic uses straight-alpha sprites. Canvas drawImage/readPixels would round
// through premultiplied bytes and discard colors in transparent texels.
async function read(name, json = false) {
  const response = await fetch("/classic/" + name);
  if (!response.ok) throw Error("리소스를 읽지 못했습니다. " + name);
  return json ? response.json() : response.arrayBuffer();
}

function paeth(a, b, c) {
  const p = a + b - c, x = Math.abs(p - a), y = Math.abs(p - b), z = Math.abs(p - c);
  return x <= y && x <= z ? a : y <= z ? b : c;
}

// The recovery contains only non-interlaced, 8-bit Texture2D exports here.
async function unpackPng(buffer, mask) {
  const src = new DataView(buffer);
  const width = src.getUint32(16), height = src.getUint32(20);
  const channels = {2: 3, 6: 4}[src.getUint8(25)];
  if (!channels || src.getUint8(24) !== 8 || src.getUint8(28) !== 0) {
    throw Error("지원되지 않는 텍스처 형식입니다.");
  }
  const blocks = [];
  for (let pos = 8; pos + 12 <= buffer.byteLength;) {
    const n = src.getUint32(pos);
    if (src.getUint32(pos + 4) === 0x49444154) blocks.push(new Uint8Array(buffer, pos + 8, n));
    pos += 12 + n;
  }
  const stream = new Blob(blocks).stream().pipeThrough(new DecompressionStream("deflate"));
  const rows = new Uint8Array(await new Response(stream).arrayBuffer());
  const stride = width * channels;
  const data = new Uint8Array(width * height * (mask ? 1 : 4));
  for (let i = 0, dest = 0, y = 0; y < height; ++y) {
    const filter = rows[i++];
    for (let j = 0; j < stride; ++j, ++i) {
      const a = j < channels ? 0 : rows[i - channels];
      const b = y ? rows[i - stride - 1] : 0;
      const c = y && j >= channels ? rows[i - channels - stride - 1] : 0;
      if (filter === 1) rows[i] += a;
      if (filter === 2) rows[i] += b;
      if (filter === 3) rows[i] += (a + b) >> 1;
      if (filter === 4) rows[i] += paeth(a, b, c);
      if (mask) {
        if (j % channels === 3) data[dest++] = rows[i];
      } else {
        data[dest++] = rows[i];
        if (channels === 3 && j % 3 === 2) data[dest++] = 255;
      }
    }
  }
  return {width, height, data};
}

function color565(palette, i, color) {
  const red = color >> 11, green = (color >> 5) & 63, blue = color & 31;
  palette[i] = (red << 3) | (red >> 2);
  palette[i + 1] = (green << 2) | (green >> 4);
  palette[i + 2] = (blue << 3) | (blue >> 2);
}

// Fixed-point interpolation weights measured on synthetic S3TC endpoint
// ramps. A BC3 block always uses the four-color mode and a separate alpha
// palette. Its 48-bit index field consists of two groups of eight texels.
const alpha5 = [51, 102, 153, 204], alpha7 = [36, 72, 109, 145, 182, 218];

export function decodeBlocks(buffer, width, height, bc3, mesa) {
  const bytes = bc3 ? 16 : 8;
  if (width % 4 || height % 4 || buffer.byteLength !== width * height * bytes / 16) {
    throw Error("압축 텍스처의 크기가 올바르지 않습니다.");
  }
  const view = new DataView(buffer), data = new Uint8Array(width * height * 4);
  const palette = new Uint8Array(12);
  const alpha = new Uint8Array(8);
  for (let y = height - 1, i = 0; y >= 0; y -= 4) {
    for (let x = 0; x < width; x += 4, i += bytes) {
      if (bc3) {
        const a = alpha[0] = view.getUint8(i), b = alpha[1] = view.getUint8(i + 1);
        alpha[6] = 0;
        alpha[7] = 255;
        const weights = a > b ? alpha7 : alpha5;
        for (let j = 0; j < weights.length; ++j) {
          const w = weights[j], n = weights.length + 1;
          alpha[j + 2] = mesa ? (a * (256 - w) + b * w) >> 8 : Math.round(a + (b - a) * (j + 1) / n);
        }
      }
      const offset = i + bytes - 8;
      const a = view.getUint16(offset, true), b = view.getUint16(offset + 2, true);
      const three = !bc3 && a <= b;
      color565(palette, 0, a);
      color565(palette, 3, b);
      for (let c = 0; c < 3; ++c) {
        const u = palette[c], v = palette[c + 3];
        palette[c + 6] = three ? (u + v + 1) >> 1 :
          mesa ? (171 * u + 85 * v) >> 8 : (2 * u + v + 1) / 3;
        palette[c + 9] = three ? 0 :
          mesa ? (86 * u + 170 * v) >> 8 : (u + 2 * v + 1) / 3;
      }
      let bits = view.getUint32(offset + 4, true), indices = 0;
      for (let v = 0; v < 4; v++) {
        if (bc3 && !(v & 1)) indices = view.getUint32(i + (v === 0 ? 2 : 5), true);
        for (let pos = ((y - v) * width + x) * 4, u = 0; u < 4; ++u, pos += 4) {
          const index = (bits & 3) * 3;
          data[pos] = palette[index];
          data[pos + 1] = palette[index + 1];
          data[pos + 2] = palette[index + 2];
          data[pos + 3] = bc3 ? alpha[indices & 7] : 255;
          bits >>>= 2;
          indices >>>= 3;
        }
      }
    }
  }
  return {width, height, data};
}

export async function loadClassic(profile) {
  const mesa = profile === "mesa";
  const [manifest, ramp] = await Promise.all([read("sprites.json", true), read("llvmpipe.json", true)]);
  const textures = {}, compressed = {};
  const names = Object.keys(manifest.files).filter(name => {
    const key = name.slice(0, -4);
    return /\.bc[13]$/.test(name) || (name.endsWith(".png") &&
      !manifest.files[key + ".bc1"] && !manifest.files[key + ".bc3"]);
  });
  // Keep the number of simultaneous large font decompressions small.
  await Promise.all(Array.from({length: 5}, async () => {
    while (names.length) {
      const name = names.pop();
      const key = name.slice(0, -4);
      const bytes = await read(name);
      if (name.endsWith(".png")) {
        textures[key] = await unpackPng(bytes, key in manifest.fonts);
      } else {
        const {width, height} = manifest.files[name], kind = name.slice(-3);
        textures[key] = decodeBlocks(bytes, width, height, kind === "bc3", mesa);
        if (!mesa) compressed[key] = {kind, data: new Uint8Array(bytes)};
      }
    }
  }));
  return {textures, manifest, ramp, mesa, compressed};
}
