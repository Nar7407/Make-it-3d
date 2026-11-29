"""OpenGL 3.3 Core Dubois anaglyph renderer and lightweight HUD / toast overlay."""

import ctypes
import os
import time

import numpy as np
import pygame
from OpenGL.GL import *

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHADERS_DIR = os.path.join(SCRIPT_DIR, "shaders")

HUD_HOLD_SECONDS = 2.0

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


def create_gl_window(title, screen_w, screen_h):
    """Create a borderless fullscreen OpenGL 3.3 Core Profile window."""
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
    pygame.display.gl_set_attribute(
        pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE
    )
    pygame.display.gl_set_attribute(pygame.GL_DOUBLEBUFFER, 1)
    pygame.display.set_mode(
        (screen_w, screen_h),
        pygame.OPENGL | pygame.DOUBLEBUF | pygame.NOFRAME,
        vsync=1,
    )
    pygame.display.set_caption(title)


def build_hud_lines(
    settings,
    capture_fps,
    infer_fps,
    render_fps,
    latency_ms,
    provider,
    capture_backend,
):
    """Format full F4 performance HUD lines."""
    return [
        f"3D: {'ON' if settings.enable_3d else 'OFF'} | Quality: {settings.quality_name} | Depth: {settings.depth_size}px | SubLock: {'ON' if settings.subtitle_lock else 'OFF'}",
        f"Parallax: {settings.max_shift:.3f} | Conv: {settings.convergence:.2f} | Inv: {'ON' if settings.invert else 'OFF'}",
        f"Capture: {capture_fps:5.1f} FPS ({capture_backend}) | Infer: {infer_fps:5.1f} FPS ({latency_ms:4.1f} ms)",
        f"Render:  {render_fps:5.1f} FPS | ORT: {provider}",
    ]


def _read_shader(filename):
    path = os.path.join(SHADERS_DIR, filename)
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def _compile_shader(stage, source):
    shader = glCreateShader(stage)
    glShaderSource(shader, source)
    glCompileShader(shader)
    if not glGetShaderiv(shader, GL_COMPILE_STATUS):
        raise RuntimeError(glGetShaderInfoLog(shader).decode("utf-8", "replace"))
    return shader


def create_program(vertex_src, fragment_src):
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


class AnaglyphRenderer:
    """OpenGL 3.3 Core fullscreen Dubois anaglyph renderer."""

    def __init__(self):
        vert_src = _read_shader("fullscreen.vert")
        frag_src = _read_shader("anaglyph.frag")
        self.program = create_program(vert_src, frag_src)
        self.vao = create_quad()
        self.frame_tex = create_texture(0)
        self.depth_tex = create_texture(1)

        self.u_frame = glGetUniformLocation(self.program, "u_frame")
        self.u_depth = glGetUniformLocation(self.program, "u_depth")
        self.u_max_shift = glGetUniformLocation(self.program, "u_max_shift")
        self.u_convergence = glGetUniformLocation(self.program, "u_convergence")
        self.u_enable_3d = glGetUniformLocation(self.program, "u_enable_3d")
        self.u_invert = glGetUniformLocation(self.program, "u_invert")
        self.u_quality_mode = glGetUniformLocation(self.program, "u_quality_mode")
        self.u_subtitle_lock = glGetUniformLocation(self.program, "u_subtitle_lock")
        self.u_letterbox_crop = glGetUniformLocation(self.program, "u_letterbox_crop")
        self.u_texel_size = glGetUniformLocation(self.program, "u_texel_size")

        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)

    def upload_frame(self, frame_rgb):
        upload_texture(self.frame_tex, 0, frame_rgb, GL_RGB8, GL_RGB)

    def upload_depth(self, depth_u8):
        upload_texture(self.depth_tex, 1, depth_u8, GL_R8, GL_RED)

    def draw(self, settings, frame_w, frame_h, screen_w, screen_h, viewport=None):
        glClearColor(0.0, 0.0, 0.0, 1.0)
        glViewport(0, 0, screen_w, screen_h)
        glClear(GL_COLOR_BUFFER_BIT)

        if viewport is not None:
            glViewport(*viewport)
        else:
            glViewport(0, 0, screen_w, screen_h)

        glUseProgram(self.program)
        glUniform1i(self.u_frame, 0)
        glUniform1i(self.u_depth, 1)
        glUniform1f(self.u_max_shift, settings.max_shift)
        glUniform1f(self.u_convergence, settings.convergence)
        glUniform1i(self.u_enable_3d, 1 if settings.enable_3d else 0)
        glUniform1i(self.u_invert, 1 if settings.invert else 0)
        glUniform1i(self.u_quality_mode, settings.quality_mode)
        glUniform1i(self.u_subtitle_lock, 1 if settings.subtitle_lock else 0)
        glUniform1i(self.u_letterbox_crop, 1 if settings.letterbox_crop else 0)
        glUniform2f(self.u_texel_size, 1.0 / max(1, frame_w), 1.0 / max(1, frame_h))
        glBindVertexArray(self.vao)
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)


class HudRenderer:
    """Top-left 2.0s auto-fading status toast + F4 multi-line performance HUD."""

    MARGIN = 14
    PAD = 8
    FONT_PX = 18
    REBUILD_S = 0.1
    PANEL_RGBA = (10, 12, 16, 210)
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
        self.toast_until = 0.0
        self.built_at = -1.0
        self.built_text = None

    def show_toast(self, now=None):
        if now is None:
            now = time.monotonic()
        self.toast_until = now + HUD_HOLD_SECONDS

    def _build(self, lines):
        rendered = [self.font.render(line, True, self.TEXT_RGB) for line in lines]
        max_w = max(s.get_width() for s in rendered)
        line_h = self.font.get_linesize()
        total_h = line_h * len(rendered)
        surface = pygame.Surface(
            (max_w + 2 * self.PAD, total_h + 2 * self.PAD), pygame.SRCALPHA
        )
        surface.fill(self.PANEL_RGBA)
        y = self.PAD
        for surf in rendered:
            surface.blit(surf, (self.PAD, y))
            y += line_h
        self.size = surface.get_size()
        self.pixels = pygame.image.tostring(surface, "RGBA", False)
        self.built_text = tuple(lines)
        self.built_at = time.monotonic()

    def draw(self, now, lines, vao, screen_w, screen_h, force_visible=False):
        if not force_visible and now >= self.toast_until:
            return
        key = tuple(lines)
        if self.pixels is None or key != self.built_text or (now - self.built_at) >= self.REBUILD_S:
            self._build(lines)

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
