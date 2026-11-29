"""Fullscreen red/cyan Dubois anaglyph viewer for a VirtualBox window.

Captures the clamped client area of the window titled ``WINDOW_TITLE`` via the
shared 3-thread GPU pipeline (DXCam WinRT/DXGI + MSS fallback -> CUDA Depth
Anything V2 -> OpenGL 3.3 Core Dubois shader).

Controls (Pygame keyboard):
    F1          toggle 3D on/off
    F2          cycle inference resolution (252 / 392 / 518)
    F3          cycle reconstruction quality (Performance / Balanced / Quality)
    F4          toggle performance HUD
    Up / Down   increase / decrease max parallax shift (0.002 steps)
    Left / Right adjust convergence plane (0.05 steps, 0.20..0.80)
    R           invert depth direction
    Esc / Q     quit
"""

import ctypes
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    ctypes.windll.user32.SetProcessDPIAware()

import os
import time

import cv2
import numpy as np
import pygame
import pygetwindow as gw
import win32gui

from core.capture import CaptureThread, FpsMeter, LatestSlot, SCREEN_H, SCREEN_W
from core.depth import DepthEstimator, DepthThread, create_session
from core.hotkeys import PYGAME_KEY_MAP
from core.renderer import (
    AnaglyphRenderer,
    HudRenderer,
    build_hud_lines,
    create_gl_window,
)
from core.settings import Settings

WINDOW_TITLE = os.environ.get("ANAGLYPH_VM_TITLE", "LinuxStream")
TOP_BAR = 32      # VirtualBox menu bar fallback inset
BOTTOM_BAR = 22   # VirtualBox status bar fallback inset
WDA_EXCLUDEFROMCAPTURE = 0x00000011


def find_vm_hwnd(title=WINDOW_TITLE):
    """Locate a visible VirtualBox window matching ``title``."""
    matches = [
        w for w in gw.getWindowsWithTitle(title)
        if w.visible and not w.isMinimized and w.width > 0 and w.height > 0
    ]
    if not matches:
        raise RuntimeError(
            f'VirtualBox window titled "{title}" not found. '
            f"Start the VM or set ANAGLYPH_VM_TITLE / WINDOW_TITLE."
        )
    return int(matches[0]._hWnd)


def get_clamped_client_region(hwnd, screen_w=SCREEN_W, screen_h=SCREEN_H):
    """Return clamped client-area dict, or None if minimized/closed."""
    if not hwnd or not win32gui.IsWindow(hwnd):
        return None
    if win32gui.IsIconic(hwnd) or not win32gui.IsWindowVisible(hwnd):
        return None

    try:
        cl, ct, cr, cb = win32gui.GetClientRect(hwnd)
        if cr - cl <= 0 or cb - ct <= 0:
            return None
        sx, sy = win32gui.ClientToScreen(hwnd, (cl, ct))
        ex, ey = win32gui.ClientToScreen(hwnd, (cr, cb))
    except Exception:
        return None

    # VirtualBox renders its menu bar & status bar inside the Qt client area.
    # Trim them when the client height is large enough to contain them.
    if (ey - sy) > (TOP_BAR + BOTTOM_BAR + 64):
        sy += TOP_BAR
        ey -= BOTTOM_BAR

    left = max(0, min(int(sx), screen_w - 1))
    top = max(0, min(int(sy), screen_h - 1))
    right = max(left + 1, min(int(ex), screen_w))
    bottom = max(top + 1, min(int(ey), screen_h))
    width = right - left
    height = bottom - top
    if width < 2 or height < 2:
        return None
    return {"left": left, "top": top, "width": width, "height": height}


def apply_window_flags(screen_w=SCREEN_W, screen_h=SCREEN_H):
    hwnd = pygame.display.get_wm_info()["window"]
    user32 = ctypes.windll.user32
    user32.SetWindowPos(hwnd, -1, 0, 0, screen_w, screen_h, 0x0040)
    if not user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE):
        print("[anaglyph] warning: SetWindowDisplayAffinity failed; capture may show the viewer")


def fit_viewport(src_w, src_h, screen_w=SCREEN_W, screen_h=SCREEN_H):
    scale = min(screen_w / max(1, src_w), screen_h / max(1, src_h))
    w, h = max(1, int(src_w * scale)), max(1, int(src_h * scale))
    return ((screen_w - w) // 2, (screen_h - h) // 2, w, h)


def main():
    hwnd = find_vm_hwnd()
    try:
        win32gui.SetForegroundWindow(hwnd)
    except Exception:
        pass

    settings = Settings.load()
    session = create_session()
    provider = session.get_providers()[0]
    estimator = DepthEstimator(
        session, size=settings.depth_size, smooth_prev=settings.smooth_prev
    )

    pygame.init()
    create_gl_window("Anaglyph VM", SCREEN_W, SCREEN_H)
    apply_window_flags()

    renderer = AnaglyphRenderer()
    hud = HudRenderer()

    frame_slot = LatestSlot()
    depth_slot = LatestSlot()

    def region_fn():
        nonlocal hwnd
        reg = get_clamped_client_region(hwnd)
        if reg is not None:
            return reg
        # Try re-acquiring if window handle changed or was temporarily recreated.
        try:
            hwnd = find_vm_hwnd()
            return get_clamped_client_region(hwnd)
        except Exception:
            return None

    capture_thread = CaptureThread(frame_slot, region_fn=region_fn, target_fps=60)
    depth_thread = DepthThread(frame_slot, depth_slot, estimator, settings)
    capture_thread.start()
    depth_thread.start()

    print(
        "[anaglyph] F1: 3D | F2: res | F3: quality | F4: HUD | F5: preset | "
        "F6: sub-lock | F7: 21:9 crop | Up/Down: parallax | Left/Right: conv | R: invert | Esc/Q: quit"
    )

    render_meter = FpsMeter()
    last_frame_seq = 0
    last_depth_seq = 0
    frame_w, frame_h = SCREEN_W, SCREEN_H
    max_frames = int(os.environ.get("ANAGLYPH_MAX_FRAMES", "0"))
    frames = 0
    start_time = time.perf_counter()

    # Seed an initial black frame & neutral depth so first draw is valid.
    renderer.upload_frame(np.zeros((64, 64, 3), dtype=np.uint8))
    renderer.upload_depth(np.full((64, 64), 115, dtype=np.uint8))

    try:
        running = True
        while running:
            now = time.monotonic()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    else:
                        action = PYGAME_KEY_MAP.get(event.key)
                        if action:
                            msg, changed = settings.apply_action(action, estimator=estimator)
                            if changed:
                                print(f"[anaglyph] {msg}")
                                hud.show_toast(now)

            frame_bgr, new_f_seq = frame_slot.get_if_new(last_frame_seq)
            if frame_bgr is not None:
                last_frame_seq = new_f_seq
                frame_h, frame_w = frame_bgr.shape[:2]
                frame_rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                renderer.upload_frame(frame_rgb)

            depth_u8, new_d_seq = depth_slot.get_if_new(last_depth_seq)
            if depth_u8 is not None:
                last_depth_seq = new_d_seq
                renderer.upload_depth(np.ascontiguousarray(depth_u8))

            viewport = fit_viewport(frame_w, frame_h)
            renderer.draw(settings, frame_w, frame_h, SCREEN_W, SCREEN_H, viewport=viewport)

            render_fps = render_meter.tick()
            if settings.show_hud:
                lines = build_hud_lines(
                    settings,
                    capture_thread.fps,
                    depth_thread.fps,
                    render_fps,
                    depth_thread.latency_ms,
                    provider,
                    capture_thread.backend_name,
                )
                hud.draw(now, lines, renderer.vao, SCREEN_W, SCREEN_H, force_visible=True)
            else:
                hud.draw(
                    now,
                    [settings.toast_banner(render_fps)],
                    renderer.vao,
                    SCREEN_W,
                    SCREEN_H,
                    force_visible=False,
                )

            pygame.display.flip()
            frames += 1
            if max_frames and frames >= max_frames:
                running = False
    finally:
        elapsed = time.perf_counter() - start_time
        capture_thread.stop()
        depth_thread.stop()
        capture_thread.join(timeout=1.5)
        depth_thread.join(timeout=1.5)
        print(
            f"[anaglyph] {frames} frames in {elapsed:.2f}s "
            f"({frames / max(elapsed, 1e-9):.1f} render fps)"
        )
        pygame.quit()


if __name__ == "__main__":
    main()
