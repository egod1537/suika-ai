import {DeviceRenderer} from "./classic-device.js";

// The playfield is a second, transparent web canvas. Its sprites use the same
// camera, textures and draw list as the software fallback. A tile contains a
// short list of quads in painter's order, including partially covered fruit.
// Blending in the shader lets us reproduce the camera's 11/11/10 conversion
// after every sprite, even on devices that round floating point attachments.
const tile = 32, levels = 16, meshLevels = 60;
const vertex = `#version 300 es
void main() {
  vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
  gl_Position = vec4(p, 0.0, 1.0);
}`;
const header = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp usampler2D;
out vec4 pixel;

`;

// Both passes use exactly the same color transfer table. The opening camera
// retains alpha and writes sRGB, with the display curve applied only once.
const transfer = `
uniform sampler2D transfer, bands;
float encode(float v) {
  int bin = min(65535, int(clamp(v, 0.0, 1.0) * 65536.0));
  vec3 entry = texelFetch(transfer, ivec2(bin & 255, bin >> 8), 0).rgb;
  float value = entry.x;
  if (v >= entry.y) {
    int edge = int(entry.z);
    while (edge < textureSize(bands, 0).x) {
      vec2 band = texelFetch(bands, ivec2(edge++, 0), 0).rg;
      if (v < band.x) break;
      value = band.y;
    }
  }
  return value;
}

vec3 encodeRGB(vec3 v) {
  return vec3(encode(v.r), encode(v.g), encode(v.b));
}
`;

const srgb = `
#define OPENING
uniform sampler2D palette;
vec3 lookup(vec3 v, int channel) {
  ivec3 indices = ivec3(v * 255.0 + 0.5);
  return vec3(texelFetch(palette, ivec2(indices.r, 0), 0)[channel],
              texelFetch(palette, ivec2(indices.g, 0), 0)[channel],
              texelFetch(palette, ivec2(indices.b, 0), 0)[channel]);
}
`;

const sampling = `
vec4 readPixel(sampler2D tex, ivec2 pos) {
  vec4 col = texelFetch(tex, pos, 0);
#ifdef OPENING
  col.rgb = lookup(col.rgb, 0);
#endif
  return col;
}

vec4 sampleFour(sampler2D tex, ivec2 a, ivec2 b, vec2 f) {
  vec4 tl = readPixel(tex, a);
  vec4 tr = readPixel(tex, ivec2(b.x, a.y));
  vec4 bl = readPixel(tex, ivec2(a.x, b.y));
  vec4 br = readPixel(tex, b);
  vec4 top = tl + f.x * (tr - tl);
  return top + f.y * (bl + f.x * (br - bl) - top);
}
`;

const drawScene = `
uniform sampler2D backdrop, atlas, quads;
uniform usampler2D tiles;
uniform int count;
#ifdef OPENING
const int slots = ${meshLevels};
#else
const int slots = ${levels};
#endif
vec3 packColor(vec3 v) {
  const vec3 units = vec3(1048576.0, 1048576.0, 524288.0);
  vec3 normal = uintBitsToFloat(floatBitsToUint(v) & uvec3(0xfffe0000u, 0xfffe0000u, 0xfffc0000u));
  return mix(normal, floor(max(v, vec3(0.0)) * units) / units, lessThan(v, vec3(1.0 / 16384.0)));
}
void main() {
  ivec2 pos = ivec2(gl_FragCoord.xy);
#ifdef OPENING
  vec3 raw = vec3(49.0, 77.0, 121.0) / 255.0;
  float opacity = 0.0;
  float last = -1.0;
#else
  vec3 rgb = texelFetch(backdrop, pos, 0).rgb;
#endif
  ivec2 slot = (pos / ${tile}) * ivec2(1, slots);
  int n = int(texelFetch(tiles, slot, 0).r);
  bool allQuads = n >= slots;
  if (allQuads) n = count;
  for (int i = 0; i < n; ++i) {
    int q = allQuads ? i : int(texelFetch(tiles, slot + ivec2(0, 1+i), 0).r);
    vec4 rect = texelFetch(quads, ivec2(0, q), 0);
    vec4 basis = texelFetch(quads, ivec2(1, q), 0);
    vec4 sprite = texelFetch(quads, ivec2(2, q), 0);
    ivec2 start = ivec2(sprite.xy);
    vec2 offset = gl_FragCoord.xy - rect.xy;
#ifdef OPENING
    // The opening atlas stores the tight mesh for each moving bubble.
    // A shared edge belongs to one triangle, even at an exact sample center.
    if (last == sprite.z) continue;
    vec4 weights = texelFetch(quads, ivec2(3, q), 0);
    vec2 bc = mat2(weights.xy, weights.zw) * offset;
    if (min(bc.x, bc.y) < 0.0 || bc.x + bc.y > 1.0) continue;
    last = sprite.z;
    vec2 uv = texelFetch(quads, ivec2(4, q), 0).xy + mat2(basis.xy, basis.zw) * offset;
#else
    vec2 local = mat2(basis.xy, basis.zw) * offset;
    vec2 uv = local + rect.zw * 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThanEqual(uv, rect.zw))) continue;
    // The only solid quad on this layer is the white aiming guide.
    if (sprite.x < 0.0) { rgb = vec3(1.0); continue; }
    if (sprite.z > 0.0) {
      vec2 m = local / sprite.z + rect.zw * 0.5;
      if (all(greaterThanEqual(m, vec2(0.0))) && all(lessThan(m, rect.zw))
          && texelFetch(atlas, start + ivec2(m), 0).a > 0.0) continue;
    }
#endif
    uv = clamp(uv - 0.5, vec2(0.0), rect.zw - 1.0);
    ivec2 a = start + ivec2(uv);
    ivec2 b = min(a + 1, start + ivec2(rect.zw) - 1);
    vec4 color = sampleFour(atlas, a, b, fract(uv));
#ifdef OPENING
    float alpha = color.a * sprite.w;
    if (alpha <= 0.0) continue;
    vec3 rgb = lookup(raw, 0);
    raw = encodeRGB(rgb + alpha * (color.rgb - rgb));
    opacity = floor((opacity + alpha * (1.0 - opacity)) * 255.0 + 0.5) / 255.0;
#else
    rgb = packColor(rgb + (color.a * sprite.w / 255.0) * (color.rgb - rgb));
#endif
  }
#ifdef OPENING
  pixel = vec4(raw, opacity);
#else
  pixel = vec4(rgb, 1.0);
#endif
}`;

const resolveScene = `
uniform sampler2D scene, backdrop;
uniform ivec2 screen;

void main() {
  ivec2 pos = ivec2(gl_FragCoord.x, float(screen.y) - gl_FragCoord.y);
  ivec2 size = textureSize(scene, 0);
  // Compute bilinear weights from integer pixel centers to avoid losing
  // fractional bits on the right/bottom of a large canvas.
  ivec2 d = 2 * screen;
  ivec2 u = max((2 * pos + 1) * size - screen, ivec2(0));
  ivec2 a = u / d, b = min(a + 1, size - 1);
  vec4 color = sampleFour(scene, a, b, vec2(u - a * d) / vec2(d));
#ifdef OPENING
  vec3 base = texelFetch(backdrop, pos, 0).rgb;
  if (color.a > 0.0) {
    vec3 bg = lookup(base, 0);
    base = encodeRGB(bg + color.a * (color.rgb - bg));
  }
  pixel = vec4(lookup(base, 1), 1.0);
#else
  pixel = vec4(encodeRGB(color.rgb), 1.0);
#endif
}`;

function program(gl, fragment, samplers, vertexSource = vertex) {
  const pipeline = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertexSource], [gl.FRAGMENT_SHADER, fragment]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(pipeline, shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(pipeline);
  if (!gl.getProgramParameter(pipeline, gl.LINK_STATUS)) {
    const log = gl.getAttachedShaders(pipeline).map(shader => gl.getShaderInfoLog(shader));
    throw Error(log.join("\n") + gl.getProgramInfoLog(pipeline));
  }
  gl.useProgram(pipeline);
  for (const [name, unit] of Object.entries(samplers)) {
    gl.uniform1i(gl.getUniformLocation(pipeline, name), unit);
  }
  return pipeline;
}

export function createPlayfield(canvas, assets, colors, mode) {
  if (!canvas || mode === "canvas") return null;
  const gl = canvas.getContext("webgl2", {
    alpha: true, antialias: false, depth: false, stencil: false,
    failIfMajorPerformanceCaveat: mode !== "webgl"
  });
  if (!gl || !gl.getExtension("EXT_color_buffer_float")) return null;
  const info = gl.getExtension("WEBGL_debug_renderer_info");
  if (mode !== "webgl" && info &&
      /swiftshader|llvmpipe|software/i.test(gl.getParameter(info.UNMASKED_RENDERER_WEBGL))) return null;
  try {
    if (!assets.mesa) {
      const s3tc = gl.getExtension("WEBGL_compressed_texture_s3tc_srgb");
      return s3tc ? new DeviceRenderer(gl, assets, s3tc, program) : null;
    }
    return new Playfield(gl, assets, colors);
  } catch (error) {
    console.warn("WebGL initialization failed. Using Canvas.", error);
    return null;
  }
}

class Playfield {
  constructor(gl, assets, colors, opening = false) {
    this.gl = gl;
    this.colors = colors;
    this.opening = opening;
    gl.disable(gl.DITHER);
    // Keep the two passes bound to separate units so starting another round
    // never requires re-uploading the playfield atlas.
    const u = this.unit = opening ? 7 : 0;
    const common = opening ? header + srgb + sampling : header + sampling;
    const extra = opening ? {palette: u + 7, backdrop: u, transfer: u + 5, bands: u + 6} : {};
    this.draw = program(gl, common + (opening ? transfer : "") + drawScene,
                        {backdrop: u, atlas: u + 1, quads: u + 2, tiles: u + 3, ...extra});
    this.resolve = program(gl, common + transfer + resolveScene,
                           {scene: u + 4, transfer: u + 5, bands: u + 6, ...extra});
    this.nquads = gl.getUniformLocation(this.draw, "count");
    this.screen = gl.getUniformLocation(this.resolve, "screen");
    this.textures = Array.from({length: opening ? 8 : 7}, () => gl.createTexture());
    this.target = gl.createFramebuffer();
    this.slots = opening ? meshLevels : levels;
    this.columns = opening ? 5 : 3;
    const capacity = opening ? 2048 : 256;
    this.quads = new Float32Array(capacity * this.columns * 4);
    this.texture(2, gl.RGBA32F, this.columns, capacity, gl.RGBA, gl.FLOAT, null);
    this.makeAtlas(assets, colors);
    if (opening) {
      const palette = new Float32Array(512);
      for (let i = 0; i < 256; ++i) {
        palette[2 * i] = colors.decode[i];
        palette[2 * i + 1] = colors.present[i] / 255;
      }
      this.texture(7, gl.RG32F, 256, 1, gl.RG, gl.FLOAT, palette);
    }
    const output = i => (opening ? i : colors.present[i]) / 255;
    const lut = new Float32Array(65536 * 3), edges = new Float32Array(colors.edges.length * 2);
    for (let i = 0; i < 65536; ++i) {
      lut[3 * i] = output(colors.lower[i]);
      lut[3 * i + 1] = colors.cutoff[i];
      lut[3 * i + 2] = colors.next[i];
    }
    for (let i = 0; i < colors.edges.length; ++i) {
      edges[i * 2] = colors.edges[i];
      edges[i * 2 + 1] = output(colors.levels[i]);
    }
    this.texture(5, gl.RGB32F, 256, 256, gl.RGB, gl.FLOAT, lut);
    this.texture(6, gl.RG32F, colors.edges.length, 1, gl.RG, gl.FLOAT, edges);
  }

  texture(unit, internal, w, h, format, type, pixels) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0 + this.unit + unit);
    gl.bindTexture(gl.TEXTURE_2D, this.textures[unit]);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, type, pixels);
  }

  makeAtlas(assets, colors) {
    const gl = this.gl, list = assets.manifest.fruit;
    const names = this.opening ?
      Object.keys(assets.textures).filter(k => k.startsWith("game_start_animation_")) :
      [...list, ...list.map(name => name + "_sadness"),
      "poppy_body", "poppy_mouth", "poppy_mouth_sad_large", "poppy_eye_open",
      "poppy_eye_close", "poppy_eye_sadness", "game_fruits_box_frontbar"];
    const placements = this.sprites = new Map(), width = this.opening ? 2880 : 1536;
    let x = 0, y = 0, height = 0;
    names.sort((a, b) => assets.textures[b].height - assets.textures[a].height);
    for (const name of names) {
      const {width: w, height: h} = assets.textures[name];
      if (x + w > width) { x = 0; y = height; }
      placements.set(name, {x, y, w, h});
      x += w;
      height = Math.max(height, y + h);
    }
    // The full-size curtain frames stay in RGBA8. Decode their four
    // neighboring texels in the shader before applying bilinear weights.
    const data = this.opening ? new Uint8Array(width * height * 4) : new Float32Array(width * height * 4);
    for (const [name, r] of placements) {
      const src = assets.textures[name].data;
      for (let j = 0, i = 0; j < r.h; ++j) {
        let p = ((r.y + j) * width + r.x) * 4;
        if (this.opening) {
          data.set(src.subarray(i, i + 4 * r.w), p);
          i += 4 * r.w;
          continue;
        }
        for (let k = 0; k < r.w; ++k, p += 4, i += 4) {
          data[p] = colors.decode[src[i]];
          data[p + 1] = colors.decode[src[i + 1]];
          data[p + 2] = colors.decode[src[i + 2]];
          data[p + 3] = src[i + 3];
        }
      }
    }
    if (this.opening) this.texture(1, gl.RGBA8, width, height, gl.RGBA, gl.UNSIGNED_BYTE, data);
    else this.texture(1, gl.RGBA32F, width, height, gl.RGBA, gl.FLOAT, data);
  }

  resize(scene, base, area) {
    const gl = this.gl;
    this.assets = scene.assets;
    const {width, height} = scene;
    this.scale = scene.scale;
    this.width = width;
    this.height = height;
    this.area = area;
    this.cols = Math.ceil(width / tile);
    this.rows = Math.ceil(height / tile);
    this.tiles = new Uint16Array(this.cols * this.rows * this.slots);
    if (this.opening) {
      this.texture(0, gl.RGBA8, base.width, base.height, gl.RGBA, gl.UNSIGNED_BYTE, null);
    } else this.texture(0, gl.RGB32F, width, height, gl.RGB, gl.FLOAT, base);
    this.texture(3, gl.R16UI, this.cols, this.rows * this.slots, gl.RED_INTEGER, gl.UNSIGNED_SHORT, null);
    if (this.opening) this.texture(4, gl.RGBA8, width, height, gl.RGBA, gl.UNSIGNED_BYTE, null);
    else this.texture(4, gl.RGBA16F, width, height, gl.RGBA, gl.HALF_FLOAT, null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.target);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.textures[4], 0);
    return gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE &&
           gl.getError() === gl.NO_ERROR;
  }

  drawOpening(image, sprites) {
    const gl = this.gl;
    if (!this.camera) {
      this.camera = new Playfield(gl, this.assets, this.colors, true);
    }
    const layer = this.camera;
    if (layer.image !== image) {
      const size = {width: 1920, height: 1080, scale: 1, assets: this.assets};
      if (!layer.resize(size, image, [0, 0, 1920, 1080])) throw Error("Animation buffer unavailable");
      layer.image = image;
    }
    gl.activeTexture(gl.TEXTURE0 + layer.unit);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, image.width, image.height, gl.RGBA, gl.UNSIGNED_BYTE, image.data);
    layer.begin();
    for (let i = 0; i < sprites.length; ++i) {
      const {name, opacity, triangles} = sprites[i];
      const image = layer.sprites.get(name);
      for (const t of triangles) layer.triangle(image, i, t, opacity);
    }
    layer.present();
  }

  begin() {
    this.count = 0;
    this.tiles.fill(0);
  }

  rectangle(x, y, w, h) {
    this.quad(x, y, w, h, 1, 1, 0, -1, 0, 0, 1);
  }

  sprite(name, x, y, sx = 1.08, sy = sx, angle = 0, opacity = 1, mask = 0) {
    const image = this.sprites.get(name);
    this.quad(x, y, image.w, image.h, sx, sy, angle, image.x, image.y, mask, opacity);
  }

  triangle(image, index, t, opacity) {
    const id = this.count++;
    this.quads.set([t.a[0], t.a[1], image.w, image.h, t.ux, t.vx, t.uy, t.vy,
                    image.x, image.y, index, opacity, t.bx, t.cx, t.by, t.cy,
                    t.a[2], t.a[3], 0, 0], 20 * id);
    this.cover(id, t.x0, t.y0, t.x1, t.y1);
  }

  quad(x, y, w, h, sx, sy, angle, u, v, mask, opacity) {
    const cos = Math.cos(angle), sin = Math.sin(angle);
    const id = this.count++;
    sx *= this.scale;
    sy *= this.scale;
    x *= this.scale;
    y *= this.scale;
    this.quads.set([x, y, w, h, cos / sx, sin / sy, -sin / sx, cos / sy,
                    u, v, mask, opacity], 12 * id);
    const rx = (Math.abs(cos * sx) * w + Math.abs(sin * sy) * h) / 2;
    const ry = (Math.abs(sin * sx) * w + Math.abs(cos * sy) * h) / 2;
    this.cover(id, x - rx, y - ry, x + rx, y + ry);
  }

  cover(id, left, top, right, bottom) {
    const x0 = Math.max(0, Math.floor(left / tile));
    const x1 = Math.min(this.cols, Math.ceil(right / tile));
    const y0 = Math.max(0, Math.floor(top / tile));
    const y1 = Math.min(this.rows, Math.ceil(bottom / tile));
    for (let j = y0; j < y1; ++j) {
      for (let i = x0; i < x1; ++i) {
        const slot = j * this.slots * this.cols + i;
        const n = ++this.tiles[slot];
        if (n < this.slots) this.tiles[slot + n * this.cols] = id;
      }
    }
  }

  present() {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE2 + this.unit);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, this.columns, this.count, gl.RGBA, gl.FLOAT, this.quads);
    gl.activeTexture(gl.TEXTURE3 + this.unit);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, this.cols, this.rows * this.slots, gl.RED_INTEGER,
                     gl.UNSIGNED_SHORT, this.tiles);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.target);
    gl.viewport(0, 0, this.width, this.height);
    const [l, , r, bottom] = this.area;
    const x = Math.max(0, Math.floor(l * this.scale) - 2);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(x, 0, Math.ceil(r * this.scale) + 2 - x, Math.ceil(bottom * this.scale) + 2);
    gl.useProgram(this.draw);
    gl.uniform1i(this.nquads, this.count);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
    const s = w / 1920, left = Math.round(l * s), height = Math.round(bottom * s);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, w, h);
    gl.scissor(left, h - height, Math.round(r * s) - left, height);
    gl.useProgram(this.resolve);
    gl.uniform2i(this.screen, w, h);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.disable(gl.SCISSOR_TEST);
  }
}
