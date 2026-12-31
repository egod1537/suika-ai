"""Generate the browser transfer functions with an offscreen Mesa color ramp.

Only synthetic colors are read. This does not open the game or use any game
frames. Run under Debian 13's llvmpipe with python3-numpy and libegl-mesa0.
"""
import ctypes as ct
import json
import os
from pathlib import Path
import sys

import numpy as np


def transfer_tables():
    os.environ["EGL_PLATFORM"] = "surfaceless"
    os.environ["LIBGL_ALWAYS_SOFTWARE"] = "true"
    egl = ct.CDLL("libEGL.so.1")
    gl = ct.CDLL("libGL.so.1")
    ptr, number = ct.c_void_p, ct.c_int

    def setup(key, result, args, *values):
        func = getattr(egl, key)
        func.argtypes, func.restype = args, result
        output = func(*values)
        if not output:
            raise RuntimeError(f"{key} failed with EGL error {egl.eglGetError():#x}")
        return output

    display = setup("eglGetDisplay", ptr, [ptr], None)
    setup("eglInitialize", number, [ptr, ptr, ptr], display, None, None)
    setup("eglBindAPI", number, [number], 0x30A2)  # EGL_OPENGL_API
    config, count = ptr(), number()
    attributes = (number * 5)(0x3033, 1, 0x3040, 8, 0x3038)
    setup("eglChooseConfig", number, [ptr, ptr, ptr, number, ptr],
          display, attributes, ct.byref(config), 1, ct.byref(count))
    context = setup("eglCreateContext", ptr, [ptr] * 4, display, config, None, None)
    setup("eglMakeCurrent", number, [ptr] * 4, display, None, None, context)
    gl.glGetString.restype = ct.c_char_p
    renderer = gl.glGetString(0x1F01).decode("ascii")
    if "llvmpipe" not in renderer:
        raise RuntimeError(f"Expected llvmpipe, got {renderer}")

    tex, framebuffer, color = 0x0DE1, 0x8D40, 0x8CE0
    srgb, rgba, floating = 0x8C43, 0x8058, 0x8814
    gl.glEnable(0x8DB9)  # FRAMEBUFFER_SRGB
    gl.glEnable(tex)
    name = number()
    gl.glGenFramebuffers(1, ct.byref(name))
    gl.glBindFramebuffer(framebuffer, name)
    names = (number * 2)()
    gl.glGenTextures(2, names)

    def image(target, fmt, width, height, data=None):
        gl.glBindTexture(tex, target)
        gl.glTexImage2D(tex, 0, fmt, width, height, 0, 0x1908, 0x1406 if fmt == floating else 0x1401,
                        None if data is None else ptr(data.ctypes.data))
        for key in (0x2800, 0x2801):
            gl.glTexParameteri(tex, key, 0x2601)

    def convert(ramp, src, dst):
        # Exact texel centers, including on the large ramp.
        width = min(len(ramp), 2048)
        height = len(ramp) // width
        assert len(ramp) == width * height and not (len(ramp) & (len(ramp) - 1))
        gl.glViewport(0, 0, width, height)
        image(names[1], dst, width, height)
        gl.glFramebufferTexture2D(framebuffer, color, tex, names[1], 0)
        if gl.glCheckFramebufferStatus(framebuffer) != 0x8CD5:
            raise RuntimeError("Incomplete probe framebuffer")
        image(names[0], src, width, height, np.repeat(ramp, 4))
        gl.glBegin(7)
        for x, y in [(0, 0), (1, 0), (1, 1), (0, 1)]:
            gl.glTexCoord2i(x, y)
            gl.glVertex2i(2*x-1, 2*y-1)
        gl.glEnd()
        data = np.empty((len(ramp), 4), dtype=np.float32 if dst == floating else np.uint8)
        gl.glReadPixels(0, 0, width, height, 0x1908, 0x1406 if dst == floating else 0x1401,
                        ptr(data.ctypes.data))
        if gl.glGetError():
            raise RuntimeError("GL error in color probe")
        return data[:, 0]

    levels = np.arange(256, dtype=np.uint8)
    decode = convert(levels, srgb, floating)
    # Wine's final 8-bit linear surface introduces another quantization step.
    present = convert(convert(levels, srgb, rgba), rgba, srgb)
    # The llvmpipe sRGB approximation can cross the same byte boundary
    # several times, in either direction. Locate every change first, then
    # refine each bracketing interval to the first float of its new band.
    n, block = 1 << 22, 1 << 18
    values = np.concatenate([convert(np.arange(i, i + block, dtype="f") / np.float32(n), floating, srgb)
                             for i in range(0, n, block)])
    changes = np.flatnonzero(values[:-1] != values[1:])
    size = 1 << (len(changes) - 1).bit_length()
    index = np.resize(changes, size)
    lower = index.astype("f") / np.float32(n)
    upper = (index + 1).astype("f") / np.float32(n)
    for _ in range(20):
        mid = (lower + upper) * 0.5
        encoded = convert(mid, floating, srgb)
        same = encoded == values[index]
        lower = np.where(same, mid, lower)
        upper = np.where(same, upper, mid)
    bands = [[0, 0], *[[float(edge), int(value)] for edge, value in
                       zip(upper[:len(changes)], values[changes + 1])]]
    return {"decode": decode.tolist(), "bands": bands, "present": present.tolist()}


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(transfer_tables(), separators=(",", ":")) + "\n")
