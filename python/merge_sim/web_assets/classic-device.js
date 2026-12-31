import {layoutText} from "./classic-raster.js";

// Browser-native texture filtering, sRGB blending and packed HDR attachments.
// This path is optional because the rounding of those operations varies by GPU.
const vertex = `#version 300 es
layout(location=0) in vec4 vertexUV;
uniform vec2 center, viewport;
uniform mat2 rotation;
uniform vec4 rect;
uniform int mode;
out vec2 coord, glyph;
void main() {
  coord = vec2((gl_VertexID & 1) == 1 ? 1.0 : 0.0, gl_VertexID >= 2 ? 1.0 : 0.0);
  glyph = rect.xy + coord * rect.zw;
  // Glyphs interpolate their actual atlas corners as vertex attributes.
  // Sprites use an inverse transform over the scissored bounding box.
  if (mode == 4) {
    coord = vertexUV.zw;
    gl_Position = vec4(vertexUV.xy * 2.0 / viewport - 1.0, 0.0, 1.0);
  } else if (mode == 3) {
    gl_Position = vec4((center + inverse(rotation) * (coord - 0.5)) * 2.0 / viewport - 1.0, 0.0, 1.0);
  } else {
    gl_Position = vec4(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0, 0.0, 1.0);
  }
}`;

const fragment = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
in vec2 coord, glyph;
uniform sampler2D image;
uniform vec4 param, tint;
uniform vec3 base, bottom, outline, back;
uniform vec2 center;
uniform mat2 rotation;
uniform float mask;
uniform int mode;
uniform bool flip, premultiply;
out vec4 pixel;
void main() {
  vec2 uv = mode >= 3 ? coord : rotation * (gl_FragCoord.xy - center) + 0.5;
  if (any(lessThan(uv, vec2(0.0))) || any(greaterThanEqual(uv, vec2(1.0)))) discard;
  if (flip) uv.y = 1.0 - uv.y;
  if (mode == 3) {
    float d = textureLod(image, glyph, 0.0).r - 0.5 + param.y;
    float a = clamp(0.5 + (d + param.z) * param.x, 0.0, 1.0);
    float face = param.z == 0.0 ? 1.0 : clamp(0.5 + (d - param.z) * param.x, 0.0, 1.0);
    vec3 rgb = mix(outline, mix(base, bottom, uv.y), face);
    if (param.w > 0.0) {
      float b = (1.0 - a) * clamp(0.5 + (d + param.w) * param.x, 0.0, 1.0);
      a += b;
      if (a > 0.0) rgb = mix(rgb, back, b / a);
    }
    pixel = vec4(rgb * a, a) * tint;
    return;
  }
  if (mask > 0.0) {
    vec2 v = (uv - 0.5) / mask + 0.5;
    if (all(greaterThanEqual(v, vec2(0.0))) && all(lessThan(v, vec2(1.0))) &&
        texelFetch(image, ivec2(v * vec2(textureSize(image, 0))), 0).a > 0.0) discard;
  }
  vec4 c = mode == 0 ? vec4(1.0) : textureLod(image, uv, 0.0);
  if (mode == 2) c.rgb = vec3(1.0);
  c *= tint;
  if (premultiply) c.rgb *= c.a;
  pixel = c;
}`;

const display = `#version 300 es
precision highp float;
precision highp sampler2D;
uniform sampler2D image;
out vec4 pixel;
void main() {
  ivec2 pos = ivec2(gl_FragCoord.xy);
  pos.y = textureSize(image, 0).y - 1 - pos.y;
  vec3 v = texelFetch(image, pos, 0).rgb;
  vec3 rgb = mix(12.92 * v, 1.055 * pow(v, vec3(1.0 / 2.4)) - 0.055, greaterThan(v, vec3(0.0031308)));
  pixel = vec4(rgb, 1.0);
}`;

const white = [1, 1, 1], black = [0, 0, 0];

export class DeviceRenderer {
  constructor(gl, assets, s3tc, program) {
    this.device = true;
    this.gl = gl;
    this.assets = assets;
    this.s3tc = s3tc;
    this.atlas = new WeakMap();
    gl.disable(gl.DITHER);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    this.draw = program(gl, fragment, {image: 0}, vertex);
    this.display = program(gl, display, {image: 0});
    const names = ["center", "rotation", "tint", "flip", "mode", "premultiply", "viewport",
                   "param", "outline", "base", "back", "rect", "bottom", "mask"];
    this.u = Object.fromEntries(names.map(k => [k, gl.getUniformLocation(this.draw, k)]));
    this.matrix = new Float32Array(4);
    this.solid = this.texture(1, 1, gl.RGBA8);
    this.background = this.frame(1920, 1080);
    this.use(this.background);
    const scale = 1.08 * 0.9271;
    // The camera sits at a large world offset. Float projection affects
    // both the center and the height by a fraction of a screen texel.
    this.sprite("game_background", 960.014, 540, scale, scale - 0.000002);
    this.check();
  }

  check() {
    const error = this.gl.getError();
    if (error) throw Error("WebGL texture or framebuffer error " + error);
  }

  texture(w, h, format, data = null, compressed = null) {
    const g = this.gl, texture = g.createTexture();
    g.bindTexture(g.TEXTURE_2D, texture);
    g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MIN_FILTER, g.LINEAR);
    g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MAG_FILTER, g.LINEAR);
    g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_S, g.CLAMP_TO_EDGE);
    g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_T, g.CLAMP_TO_EDGE);
    if (compressed) {
      const type = compressed.kind === "bc3" ? this.s3tc.COMPRESSED_SRGB_ALPHA_S3TC_DXT5_EXT :
                   this.s3tc.COMPRESSED_SRGB_S3TC_DXT1_EXT;
      g.compressedTexImage2D(g.TEXTURE_2D, 0, type, w, h, 0, compressed.data);
    } else {
      g.texStorage2D(g.TEXTURE_2D, 1, format, w, h);
      if (data) g.texSubImage2D(g.TEXTURE_2D, 0, 0, 0, w, h,
                                format === g.R8 ? g.RED : g.RGBA, g.UNSIGNED_BYTE, data);
    }
    return {texture, width: w, height: h, flip: !!compressed};
  }

  source(name) {
    const image = typeof name === "string" ? this.assets.textures[name] : name;
    if (image.texture) return image;
    if (!this.atlas.has(image)) {
      const g = this.gl;
      const compressed = typeof name === "string" ? this.assets.compressed[name] : null;
      const type = name in this.assets.manifest.fonts ? g.R8 : g.SRGB8_ALPHA8;
      const src = this.texture(image.width, image.height, type, image.data, compressed);
      src.tint = image.tint;
      this.atlas.set(image, src);
      this.check();
    }
    return this.atlas.get(image);
  }

  frame(w, h, format = this.gl.SRGB8_ALPHA8) {
    const g = this.gl;
    const dst = this.texture(w, h, format);
    dst.frame = g.createFramebuffer();
    g.bindFramebuffer(g.FRAMEBUFFER, dst.frame);
    g.framebufferTexture2D(g.FRAMEBUFFER, g.COLOR_ATTACHMENT0, g.TEXTURE_2D, dst.texture, 0);
    if (g.checkFramebufferStatus(g.FRAMEBUFFER) !== g.FRAMEBUFFER_COMPLETE) {
      throw Error("Unsupported WebGL color target");
    }
    return dst;
  }

  use(dst) {
    const g = this.gl;
    this.mode = dst === this.world ? "hdr" : "srgb";
    this.width = dst.width;
    this.height = dst.height;
    this.scale = this.width / 1920;
    this.clip();
    g.useProgram(this.draw);
    g.bindFramebuffer(g.FRAMEBUFFER, dst.frame);
    g.viewport(0, 0, dst.width, dst.height);
    g.uniform2f(this.u.viewport, dst.width, dst.height);
    g.enable(g.SCISSOR_TEST);
    g.enable(g.BLEND);
  }

  clip() {
    this.l = this.t = 0;
    this.r = this.width;
    this.b = this.height;
  }

  begin() {
    const g = this.gl, w = g.drawingBufferWidth, h = g.drawingBufferHeight;
    if (this.screen?.width !== w || this.screen.height !== h) {
      for (const dst of [this.world, this.screen, this.preview]) {
        if (!dst) continue;
        g.deleteFramebuffer(dst.frame);
        g.deleteTexture(dst.texture);
      }
      this.preview = null;
      this.world = this.frame(Math.floor(w * 0.8), Math.floor(h * 0.8), g.R11F_G11F_B10F);
      this.screen = this.frame(w, h);
      this.check();
    }
    this.use(this.world);
  }

  resolve() {
    this.use(this.screen);
    this.sprite(this.world, 960, 540, 1920 / this.world.width, 1080 / this.world.height);
  }

  snapshot() {
    const g = this.gl;
    this.preview ??= this.frame(this.width, this.height);
    g.disable(g.SCISSOR_TEST);
    g.bindFramebuffer(g.READ_FRAMEBUFFER, this.screen.frame);
    g.bindFramebuffer(g.DRAW_FRAMEBUFFER, this.preview.frame);
    g.blitFramebuffer(0, 0, this.width, this.height, 0, 0, this.width, this.height, g.COLOR_BUFFER_BIT, g.NEAREST);
    this.use(this.screen);
    return this.preview;
  }

  drawOpening(sprites, colors) {
    const g = this.gl;
    this.camera ??= this.frame(1920, 1080);
    this.use(this.camera);
    g.scissor(0, 0, 1920, 1080);
    g.clearColor(colors.decode[49], colors.decode[77], colors.decode[121], 0);
    g.clear(g.COLOR_BUFFER_BIT);
    // Draw the same projected triangles as the software and tiled paths.
    // The native path can let WebGL interpolate UVs directly.
    const size = sprites.reduce((sum, sprite) => sum + sprite.triangles.length * 12, 0);
    if (!this.vertices || size > this.vertices.length) this.vertices = new Float32Array(size);
    let offset = 0;
    for (const {name, triangles} of sprites) {
      const {width, height} = this.assets.textures[name];
      for (const {a, b, c} of triangles) {
        for (const [x, y, u, v] of [a, b, c]) {
          this.vertices.set([x, y, u / width, v / height], offset);
          offset += 4;
        }
      }
    }
    this.vertexBuffer ??= g.createBuffer();
    g.bindBuffer(g.ARRAY_BUFFER, this.vertexBuffer);
    g.bufferData(g.ARRAY_BUFFER, this.vertices, g.STREAM_DRAW);
    g.vertexAttribPointer(0, 4, g.FLOAT, false, 0, 0);
    g.enableVertexAttribArray(0);
    g.uniform1i(this.u.mode, 4);
    g.uniform1f(this.u.mask, 0);
    g.uniform1i(this.u.premultiply, true);
    g.blendFunc(g.ONE, g.ONE_MINUS_SRC_ALPHA);
    let first = 0;
    for (const {name, opacity, triangles} of sprites) {
      const src = this.source(name);
      g.bindTexture(g.TEXTURE_2D, src.texture);
      g.uniform1i(this.u.flip, src.flip);
      g.uniform4f(this.u.tint, 1, 1, 1, opacity);
      g.drawArrays(g.TRIANGLES, first, triangles.length * 3);
      first += triangles.length * 3;
    }
    g.disableVertexAttribArray(0);
    this.use(this.screen);
    this.sprite(this.camera, 960, 540, 1);
  }

  present() {
    const g = this.gl;
    g.disable(g.SCISSOR_TEST);
    g.disable(g.BLEND);
    g.bindFramebuffer(g.FRAMEBUFFER, null);
    g.useProgram(this.display);
    g.bindTexture(g.TEXTURE_2D, this.screen.texture);
    g.drawArrays(g.TRIANGLES, 0, 3);
  }

  quad(src, cx, cy, w, h, angle, opacity, mask, mode, tint) {
    const g = this.gl, u = this.u;
    const c = Math.cos(angle), s = Math.sin(angle);
    const rw = (Math.abs(w * c) + Math.abs(h * s)) / 2;
    const rh = (Math.abs(w * s) + Math.abs(h * c)) / 2;
    const x = Math.max(this.l, Math.floor(cx - rw)), y = Math.max(this.t, Math.floor(cy - rh));
    const r = Math.min(this.r, Math.ceil(cx + rw)), b = Math.min(this.b, Math.ceil(cy + rh));
    if (r <= x || b <= y) return;
    g.scissor(x, y, r - x, b - y);
    g.bindTexture(g.TEXTURE_2D, src.texture);
    g.uniform2f(u.center, cx, cy);
    this.matrix[0] = c / w;
    this.matrix[1] = s / h;
    this.matrix[2] = -s / w;
    this.matrix[3] = c / h;
    g.uniformMatrix2fv(u.rotation, false, this.matrix);
    g.uniform4f(u.tint, tint[0], tint[1], tint[2], opacity);
    g.uniform1i(u.flip, src.flip);
    g.uniform1i(u.mode, mode);
    g.uniform1f(u.mask, mask);
    const pre = mode === 3 || this.mode === "srgb";
    g.uniform1i(u.premultiply, pre);
    g.blendFuncSeparate(pre ? g.ONE : g.SRC_ALPHA, g.ONE_MINUS_SRC_ALPHA, g.ONE, g.ONE_MINUS_SRC_ALPHA);
    if (mode === 3) g.drawArrays(g.TRIANGLE_STRIP, 0, 4);
    else g.drawArrays(g.TRIANGLES, 0, 3);
  }

  rectangle(x, y, w, h, rgb, alpha = 1) {
    const s = this.scale;
    this.quad(this.solid, x * s, y * s, w * s, h * s, 0, alpha, 0, 0, rgb);
  }

  sprite(name, x, y, sx = 1.08, sy = sx, angle = 0, opacity = 1, mask = 0) {
    const src = this.source(name), s = this.scale;
    this.quad(src, x * s, y * s, src.width * sx * s, src.height * sy * s, angle, opacity, mask,
              src.tint ? 2 : 1, src.tint || white);
  }

  text(name, content, center, y, size, opts = {}) {
    // Preserve the tiny center-alignment offset of the world-space TMP mesh.
    const align = this.mode === "hdr" && name !== "RocknrollKo" ? 0.00005 * 108 : 0;
    const layout = layoutText(this, name, content, center + align, y, size, opts);
    const {quads, scale, color, outline, fade, thickness, stroke, sharpness, gap, horizontal} = layout;
    const g = this.gl, u = this.u, src = this.source(name);
    g.uniform4f(u.param, sharpness, thickness, outline ? stroke : 0, opts.underlayWidth || 0);
    g.uniform3fv(u.base, color);
    g.uniform3fv(u.bottom, opts.bottom || color);
    g.uniform3fv(u.outline, outline || color);
    g.uniform3fv(u.back, opts.underlay || black);
    for (const [a, b, w, h, x0, y0, inkW, inkH] of quads) {
      g.uniform4f(u.rect, (a - horizontal) / src.width, 1 - (b + h + horizontal) / src.height,
                  (w + 2 * horizontal) / src.width, (h + 2 * horizontal) / src.height);
      this.quad(src, x0 + inkW * .5 * scale, y0 + inkH * .5 * scale, (inkW + 2 * horizontal) * scale,
                (inkH + 2 * gap) * scale, 0, fade, 0, 3, white);
    }
  }
}
