import {Surface} from "./classic-raster.js";

const fruitPaths = ["Cherry", "Strawberry", "Grapes", "Mandarin orange", "Orange", "Apple",
                    "Pear", "Peach", "Pineapple", "Melon", "Watermelon"];
const prefix = "game_start_animation_";
const curtainFrames = [60, 64, 68, 72, 79];

// AnimationClip keys store time, value, incoming tangent and outgoing tangent.
// A non-finite tangent in the source denotes a stepped track.
export function sampleCurve(keys, time, fallback) {
  if (!keys) return fallback;
  if (time <= keys[0][0]) return keys[0][1];
  for (let i = 1; i < keys.length; ++i) {
    const [end, b, incoming] = keys[i];
    if (time >= end) continue;
    const [start, a, , outgoing] = keys[i - 1];
    if (incoming == null || outgoing == null) return a;
    const u = (time - start) / (end - start);
    return a + (b - a) * u * u * (3 - 2 * u) +
           (end - start) * u * (1 - u) * (outgoing * (1 - u) - incoming * u);
  }
  return keys.at(-1)[1];
}

// Project each vertex before interpolating texture coordinates. At the
// opening camera's large world offset, float rounding at opposite ends
// of a sprite is visible even on an opaque, stationary curtain.
function project(pos, scale, camera) {
  const f = Math.fround;
  return f(f(pos) * f(scale)) - camera * scale;
}

function projectMesh(mesh, x, y, sx, sy, angle) {
  const [width, height] = mesh.size;
  const f = Math.fround, cos = f(Math.cos(angle)), sin = f(Math.sin(angle));
  const vertices = mesh.vertices.map(([u, v]) => {
    const a = f(u * sx), b = f(v * sy);
    return [
      (1 + project(x + f(a * cos - b * sin), 0.1125, -1000)) * 960,
      (1 - project(y + f(a * sin + b * cos), 0.2, -2000)) * 540,
      u * 100 + width * .5, height * .5 - v * 100
    ];
  });
  const triangles = [];
  for (let i = 0; i < mesh.indices.length; i += 3) {
    const a = vertices[mesh.indices[i]], b = vertices[mesh.indices[i + 1]], c = vertices[mesh.indices[i + 2]];
    const x0 = Math.min(a[0], b[0], c[0]), x1 = Math.max(a[0], b[0], c[0]);
    const y0 = Math.min(a[1], b[1], c[1]), y1 = Math.max(a[1], b[1], c[1]);
    if (x1 < 0 || y1 < 0 || x0 >= 1920 || y0 >= 1080) continue;
    const dx = b[0] - a[0], dy = b[1] - a[1], ex = c[0] - a[0], ey = c[1] - a[1];
    const det = dx * ey - dy * ex;
    if (!det) continue;
    const bx = ey / det, by = -ex / det, cx = -dy / det, cy = dx / det;
    // Coefficients for barycentric coverage and the two UV gradients.
    const du = b[2] - a[2], dv = b[3] - a[3], eu = c[2] - a[2], ev = c[3] - a[3];
    triangles.push({a, b, c, bx, by, cx, cy, x0, y0, x1, y1, ux: du * bx + eu * cx,
                    uy: du * by + eu * cy, vx: dv * bx + ev * cx, vy: dv * by + ev * cy});
  }
  return triangles;
}

export function openingSprites(manifest, elapsed) {
  const [before, after] = manifest.opening;
  const first = elapsed < before.length;
  const tracks = (first ? before : after).tracks;
  const t = first ? elapsed : elapsed - before.length;
  const read = (path, key, def = 1) => sampleCurve(tracks[path]?.[key], t, def);
  const output = [];
  function add(path, name, flip = false) {
    const opacity = read(path, "m_Color.a");
    if (!read(path, "m_IsActive") || !read(path, "m_Enabled") || opacity <= 0) return;
    const f = Math.fround, texture = prefix + name;
    const x = f(f(-1001.0554) + f(read(path, "x", 1.01)));
    // GameStartAnimation adds another -1000 Y to both Start_Animation and
    // its sibling camera. The parent translation rounds after the local one.
    const y = f(f(f(-1000.2165) + f(read(path, "y", 0.48))) - 1000);
    const scale = f(read(path, "scale")), sx = flip ? -scale : scale;
    const angle = read(path, "angle", 0) * Math.PI / 180;
    const triangles = projectMesh(manifest.meshes[texture], x, y, sx, scale, angle);
    output.push({name: texture, opacity, triangles});
  }
  for (const side of ["L", "R"]) {
    const path = "Curtain_openning/cloth_" + side;
    for (const n of curtainFrames) {
      if (read(path + "/cloth_L000" + n, "m_IsActive", 0)) add(path, "cloth_" + n, side === "R");
    }
  }
  if (!first) add("Text/Go2", "go");
  if (read("Fruits", "m_IsActive")) {
    // The bubbles share sort order 101. The cherry is painted last.
    for (let i = fruitPaths.length - 1; i >= 0; --i) add("Fruits/" + fruitPaths[i], manifest.fruit[i]);
  }
  if (!first) {
    add("Text/Ready", "ready");
    add("Text/Go", "go");
    add("Text/Go1", "go");
  }
  return output;
}

// The animation camera writes to a fixed-size transparent sRGB texture.
// The final UI pass samples that texture over the live board at device size.
export class OpeningSurface {
  constructor(assets, colors) {
    const data = new Uint8Array(1920 * 1080 * 4);
    this.texture = {width: 1920, height: 1080, data};
    this.camera = new Surface(1920, 1080, assets, colors, "rgba", data);
    this.clear = new Uint32Array(data.buffer);
  }

  draw(sprites, view) {
    this.clear.fill(0x00794d31); // RGBA (49, 77, 121, 0)
    for (const {name, triangles, opacity} of sprites) {
      this.camera.triangles(this.camera.assets.textures[name], triangles, opacity);
    }
    view.sprite(this.texture, 960, 540, 1);
  }
}
