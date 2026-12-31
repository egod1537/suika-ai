// A texture sampler for the two Classic render targets. All layout coordinates
// are in the 1920 x 1080 design space, with the origin at the top left.
const clamp = x => Math.max(0, Math.min(1, x));
const linear = s => s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;

export class Colors {
  constructor({ramp, mesa}) {
    this.mesa = mesa;
    this.decode = new Float32Array(256);
    this.present = new Uint8Array(256);
    // Most UNORM16 bins have constant output. Some contain several
    // transitions because the llvmpipe approximation is non-monotonic.
    this.lower = new Uint8Array(65537);
    this.cutoff = new Float32Array(65537);
    this.next = new Uint16Array(65537);
    const bands = mesa ? [...ramp.bands] : [[0, 0]];
    for (let i = 0; i < 256; ++i) {
      this.decode[i] = mesa ? ramp.decode[i] : linear(i / 255);
      this.present[i] = mesa ? ramp.present[i] : i;
      if (i && !mesa) bands.push([linear((i - 0.5) / 255), i]);
    }
    bands.push([Infinity, 255]);
    this.edges = new Float32Array(bands.map(b => b[0]));
    this.levels = new Uint8Array(bands.map(b => b[1]));
    for (let i = 0, v = 0; i <= 65536; ++i) {
      while (i / 65536 >= this.edges[v + 1]) ++v;
      this.lower[i] = this.levels[v];
      this.cutoff[i] = this.edges[v + 1];
      this.next[i] = v + 1;
    }
  }

  encode(v) {
    if (v >= 1) return 255;
    if (v <= 0) return 0;
    v = Math.fround(v);
    const index = (v * 65536) | 0;
    if (v < this.cutoff[index]) return this.lower[index];
    let band = this.next[index];
    while (v >= this.edges[band + 1]) ++band;
    return this.levels[band];
  }
}

const float = new Float32Array(1), bits = new Uint32Array(float.buffer);
// One R11G11B10_FLOAT write. Retain six mantissa bits for R/G and five for B.
function truncate(value, blue) {
  if (value < 1 / 16384) {
    const units = blue ? 524288 : 1048576;
    return Math.floor(Math.max(0, value) * units) / units;
  }
  float[0] = value;
  bits[0] &= blue ? 0xfffc0000 : 0xfffe0000;
  return float[0];
}

const bilinear = (a, b, c, d, fx, fy) => {
  const top = a + fx * (b - a);
  return top + fy * (c + fx * (d - c) - top);
};

function channel(src, decode, a, b, c, d, fx, fy) {
  return bilinear(decode[src[a]], decode[src[b]], decode[src[c]], decode[src[d]], fx, fy);
}

// llvmpipe uses a fixed-point sampler for the one-channel TMP atlases.
// Interpolate and round each row before interpolating vertically.
function sampleByte(a, b, c, d, fx, fy) {
  const x = Math.round(fx * 256), y = Math.round(fy * 256);
  const top = a + (((b - a) * x + 128) >> 8);
  const bottom = c + (((d - c) * x + 128) >> 8);
  return top + (((bottom - top) * y + 128) >> 8);
}

// Use the same TMP baseline, padding and glyph metrics on both raster paths.
export function layoutText(surface, fontName, content, center, y, size, opts) {
  const font = surface.assets.manifest.fonts[fontName];
  const atlas = surface.assets.textures[fontName];
  const zoom = size / font.point, spacing = size * (opts.spacing || 0) / 100;
  const glyphs = [...content].map(c => font.glyphs[c] || [0, 0, 0, 0, 0, 0, font.point * 0.2778]);
  const length = glyphs.reduce((sum, glyph) => sum + glyph[6] * zoom + spacing, -spacing);
  let cursor = center - length * (opts.align === "right" ? 1 : 0.5);
  const line = y + (font.ascent + font.descent) * zoom / 2;
  const scale = zoom * surface.scale;
  const color = opts.rgb || [1, 1, 1];
  const outline = opts.outline;
  const fade = opts.alpha ?? 1;
  const thickness = (opts.dilate || 0) * 0.45;
  const stroke = (opts.stroke || 0) * 0.45;
  // TMP gets the camera's display size even on a scaled color target.
  const sharpness = (font.padding + 1) * Math.SQRT2 * scale / (surface.mode === "hdr" ? 0.8 : 1);
  const gap = opts.padding ?? 1.25, horizontal = gap + (opts.bold || 0);
  const quads = [];
  for (const [a, b, w, h, left, top, advance, inkW, inkH] of glyphs) {
    const x0 = (cursor + left * zoom) * surface.scale;
    const y0 = (line - top * zoom) * surface.scale;
    cursor += advance * zoom + spacing;
    if (!w || !h) continue;
    quads.push([a, b, w, h, x0, y0, inkW, inkH]);
  }
  return {quads, atlas, scale, color, outline, fade, thickness, stroke, sharpness, gap, horizontal};
}

export class Surface {
  constructor(width, height, assets, colors, mode = "hdr", image = null) {
    this.width = width;
    this.height = height;
    this.scale = width / 1920;
    this.assets = assets;
    this.colors = colors;
    this.mode = mode;
    this.pixels = image || new Float32Array(width * height * 3);
    this.stride = image ? 4 : 3;
    this.clip();
  }

  clip(area = [0, 0, 1920, 1080]) {
    this.l = Math.max(0, Math.floor(area[0] * this.scale));
    this.t = Math.max(0, Math.floor(area[1] * this.scale));
    this.r = Math.min(this.width, Math.ceil(area[2] * this.scale));
    this.b = Math.min(this.height, Math.ceil(area[3] * this.scale));
  }

  blend(i, value, alpha, blue) {
    const buffer = this.pixels;
    if (this.mode === "hdr") {
      buffer[i] = truncate(buffer[i] + alpha * (value - buffer[i]), blue);
    } else {
      const dst = this.colors.decode[buffer[i]];
      buffer[i] = this.colors.encode(dst + alpha * (value - dst));
    }
  }

  color(pos, r, g, b, a) {
    this.blend(pos, r, a, false);
    this.blend(pos + 1, g, a, false);
    this.blend(pos + 2, b, a, true);
    if (this.mode === "rgba") {
      const prev = this.pixels[pos + 3];
      this.pixels[pos + 3] = Math.round(prev + (255 - prev) * a);
    }
  }

  // Unity quads cover sample centers. The guide has sharp geometry at the
  // internal resolution. Its antialiasing comes from the final bilinear pass.
  rectangle(cx, cy, w, h, rgb, alpha = 1) {
    const unit = this.scale;
    const x0 = Math.max(this.l, Math.round((cx - w / 2) * unit));
    const x1 = Math.min(this.r, Math.round((cx + w / 2) * unit));
    const y0 = Math.max(this.t, Math.round((cy - h / 2) * unit));
    const y1 = Math.min(this.b, Math.round((cy + h / 2) * unit));
    if (x0 >= x1 || y0 >= y1) return;
    for (let y = y0; y < y1; ++y) {
      for (let x = x0, p = (y * this.width + x0) * this.stride; x < x1; ++x, p += this.stride) {
        this.color(p, rgb[0], rgb[1], rgb[2], alpha);
      }
    }
  }

  sample(image, i, u, v, opacity) {
    const {width: w, height: h, data: src, tint} = image;
    const {decode} = this.colors;
    const s = Math.max(0, Math.min(w - 1, u - 0.5));
    const t = Math.max(0, Math.min(h - 1, v - 0.5));
    const px = s | 0, py = t | 0, fx = s - px, fy = t - py;
    const a = (py * w + px) * 4, b = px + 1 < w ? a + 4 : a;
    const c = py + 1 < h ? a + w * 4 : a, d = c + b - a;
    const alpha = bilinear(src[a + 3], src[b + 3], src[c + 3], src[d + 3], fx, fy) * opacity / 255;
    if (alpha <= 0) return;
    if (tint) this.color(i, tint[0], tint[1], tint[2], alpha);
    else this.color(i,
      channel(src, decode, a, b, c, d, fx, fy),
      channel(src, decode, a + 1, b + 1, c + 1, d + 1, fx, fy),
      channel(src, decode, a + 2, b + 2, c + 2, d + 2, fx, fy), alpha);
  }

  triangles(image, mesh, opacity) {
    for (const t of mesh) {
      const left = Math.max(this.l, Math.round(t.x0)), right = Math.min(this.r, Math.round(t.x1));
      const top = Math.max(this.t, Math.round(t.y0)), bottom = Math.min(this.b, Math.round(t.y1));
      const [ax, ay, u, v] = t.a;
      for (let y = top; y < bottom; ++y) {
        const dy = y + .5 - ay;
        for (let x = left, i = (y * this.width + left) * this.stride; x < right; ++x, i += this.stride) {
          const dx = x + .5 - ax;
          const b = dx * t.bx + dy * t.by, c = dx * t.cx + dy * t.cy;
          if (b < 0 || c < 0 || b + c > 1) continue;
          this.sample(image, i, u + dx * t.ux + dy * t.uy, v + dx * t.vx + dy * t.vy, opacity);
        }
      }
    }
  }

  sprite(name, cx, cy, scaleX = 1.08, scaleY = scaleX, angle = 0, opacity = 1, mask = 0) {
    const image = typeof name === "string" ? this.assets.textures[name] : name;
    if (!image || !scaleX || !scaleY || opacity <= 0) return;
    const {width: w, height: h, data: src} = image;
    const cos = Math.cos(angle), sin = Math.sin(angle);
    const sx = scaleX * this.scale, sy = scaleY * this.scale;
    const xCenter = cx * this.scale, yCenter = cy * this.scale;
    const rw = (w * Math.abs(sx * cos) + h * Math.abs(sy * sin)) * 0.5;
    const rh = (h * Math.abs(sy * cos) + w * Math.abs(sx * sin)) * 0.5;
    const x0 = Math.max(this.l, Math.round(xCenter - rw)), x1 = Math.min(this.r, Math.round(xCenter + rw));
    const y0 = Math.max(this.t, Math.round(yCenter - rh)), y1 = Math.min(this.b, Math.round(yCenter + rh));
    if (x0 >= x1 || y0 >= y1) return;
    const du = cos / sx, dv = sin / sy;
    for (let y = y0; y < y1; ++y) {
      const dy = y + 0.5 - yCenter;
      let u = (x0 + 0.5 - xCenter) * du - dy * sin / sx + w / 2;
      let v = (x0 + 0.5 - xCenter) * dv + dy * cos / sy + h / 2;
      let i = (y * this.width + x0) * this.stride;
      for (let x = x0; x < x1; ++x, u += du, v += dv, i += this.stride) {
        if (u < 0 || u >= w || v < 0 || v >= h) continue;
        if (mask > 0) {
          const mx = Math.floor((u - w / 2) / mask + w / 2);
          const my = Math.floor((v - h / 2) / mask + h / 2);
          if (mx >= 0 && mx < w && my >= 0 && my < h && src[(my * w + mx) * 4 + 3] > 0) continue;
        }
        this.sample(image, i, u, v, opacity);
      }
    }
  }

  text(fontName, content, center, y, size, opts = {}) {
    const {quads, atlas, scale, color, outline, fade, thickness, stroke, sharpness, gap, horizontal} =
      layoutText(this, fontName, content, center, y, size, opts);
    const texels = atlas.data, stride = atlas.width;
    const sample = this.colors.mesa ? sampleByte : bilinear;
    for (const [a, b, w, h, x0, y0, inkW, inkH] of quads) {
      const minX = Math.max(0, Math.round(x0 - horizontal * scale));
      const maxX = Math.min(this.width, Math.round(x0 + (inkW + horizontal) * scale));
      const minY = Math.max(0, Math.round(y0 - gap * scale));
      const maxY = Math.min(this.height, Math.round(y0 + (inkH + gap) * scale));
      for (let j = minY; j < maxY; ++j) {
        const v = ((j + 0.5 - y0) / scale + gap) / (inkH + 2 * gap);
        const ty = atlas.height - b - h - horizontal + v * (h + 2 * horizontal) - 0.5;
        const iy = Math.floor(ty), fy = ty - iy;
        for (let i = minX; i < maxX; ++i) {
          const u = ((i + 0.5 - x0) / scale + horizontal) / (inkW + 2 * horizontal);
          const tx = a - horizontal + u * (w + 2 * horizontal) - 0.5;
          const ix = Math.floor(tx), fx = tx - ix, p = iy * stride + ix;
          const sdf = sample(texels[p], texels[p + 1], texels[p + stride], texels[p + stride + 1], fx, fy) / 255;
          const d = sdf - 0.5 + thickness;
          const edge = clamp(0.5 + (d + stroke) * sharpness);
          let opacity = edge;
          const face = outline ? clamp(0.5 + (d - stroke) * sharpness) : 1;
          let red = color[0], green = color[1], blue = color[2];
          if (opts.bottom) {
            red += v * (opts.bottom[0] - red);
            green += v * (opts.bottom[1] - green);
            blue += v * (opts.bottom[2] - blue);
          }
          if (outline) {
            red = outline[0] + face * (red - outline[0]);
            green = outline[1] + face * (green - outline[1]);
            blue = outline[2] + face * (blue - outline[2]);
          }
          if (opts.underlay && edge < 1) {
            const back = (1 - edge) * clamp(0.5 + (d + opts.underlayWidth) * sharpness);
            opacity += back;
            if (opacity > 0) {
              red += (opts.underlay[0] - red) * back / opacity;
              green += (opts.underlay[1] - green) * back / opacity;
              blue += (opts.underlay[2] - blue) * back / opacity;
            }
          }
          if (opacity > 0) this.color((j * this.width + i) * this.stride, red, green, blue, opacity * fade);
        }
      }
    }
  }
}

// The background camera first samples the BC1 texture on a 1920x1080 sRGB
// surface. Its RawImage is another child of the same 0.9271-scale transform.
export function backgroundTexture(assets, colors) {
  const data = new Uint8Array(1920 * 1080 * 4);
  const first = new Surface(1920, 1080, assets, colors, "srgb", data);
  const scale = 1.08 * 0.9271;
  // The source and its camera sit 3000 units away. The float transform
  // quantizes the edges by a fraction of a texel.
  first.sprite("game_background", 960.014, 540, scale - 0.000002, scale);
  for (let i = 3; i < data.length; i += 4) data[i] = 255;
  return {width: 1920, height: 1080, data};
}

export function resolve(source, output, xMin, yMin, xMax, yMax) {
  const {pixels, width, height, colors} = source;
  const dest = output.pixels, sx = width / output.width, sy = height / output.height;
  for (let y = yMin; y < yMax; ++y) {
    const v = Math.min(height - 1, Math.max(0, (y + 0.5) * sy - 0.5));
    const row = Math.floor(v), fy = v - row, next = row + 1 < height ? 3 * width : 0;
    let i = (y * output.width + xMin) * 4;
    for (let x = xMin; x < xMax; ++x) {
      const u = Math.min(width - 1, Math.max(0, (x + 0.5) * sx - 0.5));
      const col = Math.floor(u), fx = u - col;
      const l = (row * width + col) * 3, r = col + 1 < width ? l + 3 : l;
      for (let c = 0; c < 3; ++c) {
        dest[i++] = colors.encode(bilinear(pixels[l + c], pixels[r + c], pixels[l + c + next], pixels[r + c + next], fx, fy));
      }
      dest[i++] = 255;
    }
  }
}
