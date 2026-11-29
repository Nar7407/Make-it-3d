"""Shared pipeline for the red/cyan Dubois anaglyph viewers.

anaglyph_desktop.py draws this over the whole desktop, anaglyph_vm.py draws it
for a VirtualBox window.  Capture cascade, depth pipeline, shaders and the HUD
live here so both viewers look and behave identically.
"""

import ctypes
import glob
import json
import os
import site
import threading
import time

import cv2
import mss
import numpy as np

# pip-installed CUDA runtime wheels live outside the default DLL search path.
# This must happen before onnxruntime is imported.
for _sp in site.getsitepackages():
    for _d in glob.glob(os.path.join(_sp, "nvidia", "*", "bin")):
        os.environ["PATH"] = _d + os.pathsep + os.environ["PATH"]

import onnxruntime as ort
import pygame
from OpenGL.GL import *
from huggingface_hub import hf_hub_download

try:
    import dxcam
except Exception:  # missing D3D11 / WinRT runtime
    dxcam = None

SCREEN_W, SCREEN_H = 1920, 1080
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_REPO = "onnx-community/depth-anything-v2-small"
MODEL_FILE = "onnx/model.onnx"
MODEL_DIR = os.path.join(SCRIPT_DIR, "models")
MODEL_TARGET = os.path.join(MODEL_DIR, "model.onnx")

# All multiples of 14, as the model's patch size requires.  252 is the
# real-time default; F2 cycles up for stills / high-detail footage.
DEPTH_SIZES = (252, 392, 518)
DEPTH_SIZE_DEFAULT = 252

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

SMOOTH_PREV = 0.65          # temporal weight of the previous depth map
SCENE_CUT_DIFF = 28.0       # mean |gray delta| (0..255) that means "hard cut"
CUT_GRID = (36, 64)         # downsampled grayscale used for the cut test

PERCENTILES = (2.0, 98.0)   # depth normalization window
BILATERAL_D = 5
BILATERAL_SIGMA_COLOR = 28.0
BILATERAL_SIGMA_SPACE = 5.0

CONVERGENCE_DEFAULT = 0.45
CONVERGENCE_MIN, CONVERGENCE_MAX, CONVERGENCE_STEP = 0.20, 0.80, 0.05

MAX_SHIFT_DEFAULT = 0.013
MAX_SHIFT_STEP = 0.002
MAX_SHIFT_MIN = 0.0
MAX_SHIFT_MAX = 0.04

HUD_HOLD_SECONDS = 2.0

VERTEX_SRC = """#version 330 core
layout(location = 0) in vec2 a_pos;
out vec2 v_uv;
void main() {
    v_uv = vec2(a_pos.x * 0.5 + 0.5, 0.5 - a_pos.y * 0.5);
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
"""

# Dubois red/cyan matrices (column-major, from Dubois 2001).
FRAGMENT_SRC = """#version 330 core
in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_frame;
uniform sampler2D u_depth;
uniform float u_max_shift;
uniform float u_convergence;
uniform int u_enable_3d;
uniform int u_invert;

const mat3 DUBOIS_L = mat3(
    0.456100, -0.0400822, -0.0152161,
    0.500484, -0.0378246, -0.0205971,
    0.176381, -0.0157589, -0.00546856
);
const mat3 DUBOIS_R = mat3(
    -0.0434706, 0.378476, -0.0721527,
    -0.0879388, 0.73364, -0.112961,
    -0.00155529, -0.0184503, 1.2264
);

void main() {
    vec3 flat_color = texture(u_frame, v_uv).rgb;
    if (u_enable_3d == 0) {
        frag_color = vec4(flat_color, 1.0);
        return;
    }
    float d = texture(u_depth, v_uv).r;
    if (u_invert == 1) {
        d = 1.0 - d;
    }
    float off = (d - u_convergence) * u_max_shift;
    vec3 left  = texture(u_frame, v_uv + vec2(off, 0.0)).rgb;
    vec3 right = texture(u_frame, v_uv - vec2(off, 0.0)).rgb;
    frag_color = vec4(clamp(DUBOIS_L * left + DUBOIS_R * right, 0.0, 1.0), 1.0);
}
"""

HUD_VERTEX_SRC = """#version 330 core
layout(location = 0) in vec2 a_pos;
uniform vec4 u_rect;
uniform vec2 u_screen;
out vec2 v_uv;
void main() {
    vec2 u = a_pos * 0.5 + 0.5;
    v_uv = vec2(u.x, 1.0 - u.y);
    vec2 px = u_rect.xy + u * u_rect.zw;
    gl_Position = vec4(px / u_screen * 2.0 - 1.0, 0.0, 1.0);
}
"""

HUD_FRAGMENT_SRC = """#version 330 core
in vec2 v_uv;
out vec4 frag_color;
uniform sampler2D u_tex;
void main() {
    frag_color = texture(u_tex, v_uv);
}
"""


def _model_candidates():
    yield MODEL_TARGET
    yield os.path.join(MODEL_DIR, "onnx", "model.onnx")
    yield os.path.join(SCRIPT_DIR, "onnx", "model.onnx")
    yield os.path.join(os.path.dirname(SCRIPT_DIR), "onnx", "model.onnx")
    yield r"C:\Users\hp\Downloads\red Cyan 3d\onnx\model.onnx"
    cache = os.path.join(
        os.path.expanduser("~"), ".cache", "huggingface", "hub",
        "models--onnx-community--depth-anything-v2-small",
        "snapshots", "*", "onnx", "model.onnx",
    )
    yield from sorted(glob.glob(cache))


def ensure_model():
    """Reuse a local model.onnx (99 MB); download it once into models/."""
    for path in _model_candidates():
        if os.path.isfile(path) and os.path.getsize(path) > 1_000_000:
            print(f"[anaglyph] model: {path}")
            return path

    os.makedirs(MODEL_DIR, exist_ok=True)
    print(f"[anaglyph] downloading {MODEL_REPO}/{MODEL_FILE} ...")
    hf_hub_download(MODEL_REPO, MODEL_FILE, local_dir=MODEL_DIR)
    downloaded = os.path.join(MODEL_DIR, "onnx", "model.onnx")
    try:
        os.replace(downloaded, MODEL_TARGET)
    except OSError:
        return downloaded
    return MODEL_TARGET


def create_session(model_path=None):
    path = model_path or ensure_model()
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    try:
        session = ort.InferenceSession(
            path,
            sess_options=options,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
    except Exception as exc:
        print(f"[anaglyph] CUDA session unavailable ({exc}); using CPU")
        session = ort.InferenceSession(
            path, sess_options=options, providers=["CPUExecutionProvider"]
        )
    print(f"[anaglyph] ONNX provider: {session.get_providers()[0]}")
    return session


class DepthEstimator:
    """Depth Anything V2 with percentile scaling, cut detection and smoothing.

    Depth Anything V2 predicts *inverse* relative depth: larger values are
    closer.  That ordering is kept so the shader's positive parallax pulls
    near content towards the viewer.
    """

    def __init__(self, session, size=DEPTH_SIZE_DEFAULT):
        self.session = session
        self.input = session.get_inputs()[0]
        self.input_name = self.input.name
        self.dtype = np.float16 if "float16" in self.input.type else np.float32

        shape = list(self.input.shape)
        if len(shape) != 4:
            raise RuntimeError(f"expected a 4-D image input, got {shape}")
        # NCHW vs NHWC decided from the channel dimension, not the name.
        self.nchw = shape[3] != 3 or shape[1] == 3
        hw = (shape[2], shape[3]) if self.nchw else (shape[1], shape[2])
        self.fixed_hw = None
        if all(isinstance(d, int) and d > 0 for d in hw):
            self.fixed_hw = (hw[0], hw[1])
            size = hw[0]

        if self.fixed_hw:
            size = self.fixed_hw[0]
            self.sizes = [size]
        else:
            self.sizes = list(DEPTH_SIZES)
            if size not in self.sizes:
                size = DEPTH_SIZE_DEFAULT
        self.size = size

        self.prev = None
        self.prev_gray = None
        self.last_cut = False

    def _canvas_hw(self):
        if self.fixed_hw:
            return self.fixed_hw
        return self.size, self.size

    def _prepare(self, frame_bgr):
        ch, cw = self._canvas_hw()
        h, w = frame_bgr.shape[:2]
        scale = min(cw / w, ch / h)
        nw = max(1, min(cw, int(round(w * scale))))
        nh = max(1, min(ch, int(round(h * scale))))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=interp)

        canvas = np.zeros((ch, cw, 3), np.uint8)
        top, left = (ch - nh) // 2, (cw - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - MEAN) / STD
        if self.nchw:
            tensor = rgb.transpose(2, 0, 1)[None]
        else:
            tensor = rgb[None]
        return np.ascontiguousarray(tensor, dtype=self.dtype), top, left, nh, nw

    def _scene_cut(self, frame_bgr):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (CUT_GRID[1], CUT_GRID[0]), interpolation=cv2.INTER_AREA)
        previous = self.prev_gray
        self.prev_gray = small
        if previous is None or previous.shape != small.shape:
            return True
        return float(cv2.absdiff(small, previous).mean()) > SCENE_CUT_DIFF

    def cycle_size(self):
        if len(self.sizes) < 2:
            return self.size
        index = self.sizes.index(self.size) if self.size in self.sizes else 0
        self.size = self.sizes[(index + 1) % len(self.sizes)]
        self.prev = None
        return self.size

    def run(self, frame_bgr):
        tensor, top, left, nh, nw = self._prepare(frame_bgr)
        try:
            output = self.session.run(None, {self.input_name: tensor})[0]
        except Exception as exc:
            if self.size == DEPTH_SIZE_DEFAULT:
                raise
            print(f"[anaglyph] depth {self.size}px failed ({exc}); using {DEPTH_SIZE_DEFAULT}px")
            if self.size in self.sizes:
                self.sizes.remove(self.size)
            self.size = DEPTH_SIZE_DEFAULT
            self.prev = None
            return self.run(frame_bgr)

        depth = np.squeeze(np.asarray(output, dtype=np.float32))
        if depth.ndim != 2:
            depth = depth.reshape(depth.shape[-2], depth.shape[-1])
        ch, cw = self._canvas_hw()
        if depth.shape != (ch, cw):
            depth = cv2.resize(depth, (cw, ch), interpolation=cv2.INTER_LINEAR)

        active = depth[top:top + nh, left:left + nw]
        lo, hi = (float(v) for v in np.percentile(active, PERCENTILES))
        span = hi - lo
        if span < 1e-6:
            lo, hi = float(active.min()), float(active.max())
            span = hi - lo
        if span < 1e-6:
            normalized = np.full_like(active, 127.5, dtype=np.float32)
        else:
            normalized = np.clip((active - lo) * (255.0 / span), 0.0, 255.0)
            normalized = normalized.astype(np.float32)

        cut = self._scene_cut(frame_bgr)
        self.last_cut = cut
        if self.prev is not None and self.prev.shape == normalized.shape and not cut:
            normalized = SMOOTH_PREV * self.prev + (1.0 - SMOOTH_PREV) * normalized

        normalized = cv2.bilateralFilter(
            normalized, BILATERAL_D, BILATERAL_SIGMA_COLOR, BILATERAL_SIGMA_SPACE
        )
        self.prev = normalized
        return self.prev

    __call__ = run


class View:
    """Render settings and the hotkeys that change them."""

    def __init__(self):
        self.enable_3d = True
        self.invert = False
        self.max_shift = MAX_SHIFT_DEFAULT
        self.convergence = CONVERGENCE_DEFAULT

    def handle(self, name):
        """Apply a hotkey name; return a log line, or None if unknown."""
        if name == "f1":
            self.enable_3d = not self.enable_3d
            return f"3D {'on' if self.enable_3d else 'off'}"
        if name == "up":
            self.max_shift = round(min(MAX_SHIFT_MAX, self.max_shift + MAX_SHIFT_STEP), 3)
            return f"maxShift {self.max_shift:.3f}"
        if name == "down":
            self.max_shift = round(max(MAX_SHIFT_MIN, self.max_shift - MAX_SHIFT_STEP), 3)
            return f"maxShift {self.max_shift:.3f}"
        if name == "left":
            self.convergence = round(max(CONVERGENCE_MIN, self.convergence - CONVERGENCE_STEP), 2)
            return f"convergence {self.convergence:.2f}"
        if name == "right":
            self.convergence = round(min(CONVERGENCE_MAX, self.convergence + CONVERGENCE_STEP), 2)
            return f"convergence {self.convergence:.2f}"
        if name == "r":
            self.invert = not self.invert
            return f"depth inverted: {self.invert}"
        return None

    def status(self, depth_size, fps):
        return (
            f"3D: {'ON' if self.enable_3d else 'OFF'} | Depth: {depth_size} | "
            f"Conv: {self.convergence:.2f} | FPS: {fps:.1f}"
        )


class FpsMeter:
    """Frames per second over a sliding window."""

    def __init__(self, window=0.5):
        self.window = window
        self.frames = 0
        self.t0 = time.perf_counter()
        self.fps = 0.0

    def tick(self):
        self.frames += 1
        now = time.perf_counter()
        spent = now - self.t0
        if spent >= self.window:
            self.fps = self.frames / spent
            self.frames = 0
            self.t0 = now
        return self.fps


def _compile_shader(stage, source):
    shader = glCreateShader(stage)
    glShaderSource(shader, source)
    glCompileShader(shader)
    if not glGetShaderiv(shader, GL_COMPILE_STATUS):
        raise RuntimeError(glGetShaderInfoLog(shader).decode("utf-8", "replace"))
    return shader


def create_program(vertex_src=VERTEX_SRC, fragment_src=FRAGMENT_SRC):
    vs = _compile_shader(GL_VERTEX_SHADER, vertex_src)
    fs = _compile_shader(GL_FRAGMENT_SHADER, fragment_src)
    program = glCreateProgram()
    glAttachShader(program, vs)
    glAttachShader(program, fs)
    glLinkProgram(program)
    if not glGetProgramiv(program, GL_LINK_STATUS):
        raise RuntimeError(glGetProgramInfoLog(program).decode("utf-8", "replace"))
    glDeleteShader(vs)
    glDeleteShader(fs)
    return program


def create_quad():
    vao = glGenVertexArrays(1)
    glBindVertexArray(vao)
    vbo = glGenBuffers(1)
    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    verts = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype=np.float32)
    glBufferData(GL_ARRAY_BUFFER, verts.nbytes, verts, GL_STATIC_DRAW)
    glEnableVertexAttribArray(0)
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, ctypes.c_void_p(0))
    return vao


def create_texture(unit):
    tex = glGenTextures(1)
    glActiveTexture(GL_TEXTURE0 + unit)
    glBindTexture(GL_TEXTURE_2D, tex)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
    return tex


def upload_texture(tex, unit, data, internal_format, fmt):
    glActiveTexture(GL_TEXTURE0 + unit)
    glBindTexture(GL_TEXTURE_2D, tex)
    h, w = data.shape[:2]
    glTexImage2D(GL_TEXTURE_2D, 0, internal_format, w, h, 0, fmt, GL_UNSIGNED_BYTE, data)


class Hud:
    """Crisp status banner, visible for a couple of seconds after a hotkey."""

    MARGIN = 14
    PAD = 7
    FONT_PX = 18
    REBUILD_S = 0.1
    PANEL_RGBA = (8, 10, 12, 205)
    TEXT_RGB = (236, 240, 244)

    def __init__(self):
        pygame.font.init()
        self.font = pygame.font.SysFont("consolas,segoeui,arial", self.FONT_PX, bold=True)
        self.program = create_program(HUD_VERTEX_SRC, HUD_FRAGMENT_SRC)
        self.u_tex = glGetUniformLocation(self.program, "u_tex")
        self.u_rect = glGetUniformLocation(self.program, "u_rect")
        self.u_screen = glGetUniformLocation(self.program, "u_screen")
        self.texture = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self.texture)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        self.size = (0, 0)
        self.pixels = None
        self.until = 0.0
        self.built_at = -1.0
        self.built_text = None

    def show(self, now):
        self.until = now + HUD_HOLD_SECONDS

    def visible(self, now):
        return now < self.until

    def _build(self, text):
        label = self.font.render(text, True, self.TEXT_RGB)
        w, h = label.get_size()
        surface = pygame.Surface((w + 2 * self.PAD, h + 2 * self.PAD), pygame.SRCALPHA)
        surface.fill(self.PANEL_RGBA)
        surface.blit(label, (self.PAD, self.PAD))
        self.size = surface.get_size()
        self.pixels = pygame.image.tostring(surface, "RGBA", False)
        self.built_text = text
        self.built_at = time.monotonic()

    def draw(self, now, text, vao, screen_w, screen_h):
        if not self.visible(now):
            return
        if self.pixels is None or text != self.built_text or now - self.built_at >= self.REBUILD_S:
            self._build(text)
        w, h = self.size
        glViewport(0, 0, screen_w, screen_h)
        glUseProgram(self.program)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.texture)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, self.pixels)
        glUniform1i(self.u_tex, 0)
        glUniform4f(self.u_rect, self.MARGIN, screen_h - self.MARGIN - h, w, h)
        glUniform2f(self.u_screen, screen_w, screen_h)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glBindVertexArray(vao)
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)
        glDisable(GL_BLEND)


def key_down(vk):
    """True while a Windows virtual-key code is held, even unfocused."""
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)


class DXCamCapture:
    """dxcam running its own 60 fps capture thread into a ring buffer."""

    def __init__(self, camera, backend):
        self.camera = camera
        self.backend = backend
        self.ticks = None
        self.misses = 0

    def latest(self):
        frame, ticks = self.camera.get_latest_frame(with_timestamp=True)
        if frame is None:
            self.misses += 1
            if self.misses > 10:
                raise RuntimeError("capture stopped delivering frames")
            return None, False
        self.misses = 0
        is_new = ticks != self.ticks
        self.ticks = ticks
        return frame, is_new

    def close(self):
        for step in (self.camera.stop, self.camera.release):
            try:
                step()
            except Exception:
                pass


class MssCapture:
    """GDI fallback: full primary monitor, always a "new" frame."""

    def __init__(self):
        self.sct = mss.mss()
        self.monitor = next(
            (m for m in self.sct.monitors if m.get("is_primary")), self.sct.monitors[1]
        )
        print(f"[anaglyph] capture: mss (GDI fallback) {self.monitor['width']}x{self.monitor['height']}")

    def latest(self):
        raw = np.asarray(self.sct.grab(self.monitor))
        return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR), True

    def close(self):
        self.sct.close()


def _start_dxcam(backend):
    camera = dxcam.create(output_idx=0, output_color="BGR", backend=backend)
    try:
        camera.start(target_fps=60, video_mode=True)
        deadline = time.perf_counter() + 3.0
        while time.perf_counter() < deadline:
            frame = camera.grab()
            if frame is not None:
                print(
                    f"[anaglyph] capture: dxcam {backend} "
                    f"{frame.shape[1]}x{frame.shape[0]} @60fps"
                )
                return DXCamCapture(camera, backend)
            time.sleep(0.01)
        raise RuntimeError("no frames within 3 s")
    except BaseException:
        try:
            camera.stop()
        except Exception:
            pass
        try:
            camera.release()
        except Exception:
            pass
        raise


def create_capture():
    """60 fps video-mode capture: WinRT, then DXGI, then mss.

    WinRT first because Optimus laptops often expose the duplicate output on
    the iGPU-only adapter where DXGI's DuplicateOutput fails.
    """
    if dxcam is not None:
        for backend in ("winrt", "dxgi"):
            try:
                return _start_dxcam(backend)
            except Exception as exc:
                print(f"[anaglyph] dxcam {backend} unavailable: {exc}")
    return MssCapture()
