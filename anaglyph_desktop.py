"""Full-screen red/cyan Dubois anaglyph overlay for the Windows desktop.

Captures the primary monitor via the shared 3-thread GPU pipeline (DXCam
WinRT/DXGI + MSS fallback -> CUDA Depth Anything V2 -> OpenGL 3.3 Core
Dubois shader) and draws a click-through, capture-excluded fullscreen overlay.

Controls (global, edge-detected with GetAsyncKeyState):
    F1          toggle 3D on/off
    F2          cycle inference resolution (252 / 392 / 518)
    F3          cycle reconstruction quality (Performance / Balanced / Quality)
    F4          toggle performance HUD
    Up / Down   increase / decrease max parallax shift (0.002 steps)
    Left / Right adjust convergence plane (0.05 steps, 0.20..0.80)
    R           invert depth direction
    Ctrl + Q    quit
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

from core.capture import CaptureThread, FpsMeter, LatestSlot, SCREEN_H, SCREEN_W
from core.depth import DepthEstimator, DepthThread, create_session
from core.hotkeys import GlobalHotkeys
from core.renderer import (
    AnaglyphRenderer,
    HudRenderer,
    build_hud_lines,
    create_gl_window,
)
from core.settings import Settings


def apply_overlay_flags(screen_w=SCREEN_W, screen_h=SCREEN_H):
    """Apply HWND_TOPMOST, click-through WS_EX_TRANSPARENT, and WDA_EXCLUDEFROMCAPTURE."""
    hwnd = pygame.display.get_wm_info()["window"]
    user32 = ctypes.windll.user32
    GWL_EXSTYLE = -20
    WS_EX_LAYERED = 0x00080000
    WS_EX_TRANSPARENT = 0x00000020
    LWA_ALPHA = 0x2
    HWND_TOPMOST = -1
    SWP_SHOWWINDOW = 0x0040
    SWP_NOACTIVATE = 0x0010
    WDA_EXCLUDEFROMCAPTURE = 0x00000011

    ex_style = user32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE)
    target_style = ex_style | WS_EX_LAYERED | WS_EX_TRANSPARENT
    user32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, target_style)
    user32.SetLayeredWindowAttributes(hwnd, 0, 255, LWA_ALPHA)
    user32.SetWindowPos(
        hwnd, HWND_TOPMOST, 0, 0, screen_w, screen_h, SWP_SHOWWINDOW | SWP_NOACTIVATE
    )

    actual_style = user32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE)
    click_through = bool((actual_style & WS_EX_LAYERED) and (actual_style & WS_EX_TRANSPARENT))
    if not click_through:
        print("[anaglyph] warning: click-through WS_EX_LAYERED | WS_EX_TRANSPARENT not verified")

    excluded = bool(user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE))
    if not excluded:
        print("[anaglyph] warning: SetWindowDisplayAffinity failed; capture may show the overlay")

    return {"click_through": click_through, "capture_excluded": excluded}


def main():
    settings = Settings.load()
    session = create_session()
    provider = session.get_providers()[0]
    estimator = DepthEstimator(
        session, size=settings.depth_size, smooth_prev=settings.smooth_prev
    )

    pygame.init()
    create_gl_window("Anaglyph Desktop", SCREEN_W, SCREEN_H)
    flags = apply_overlay_flags()
    print(
        f"[anaglyph] overlay flags: click_through={flags['click_through']} "
        f"capture_excluded={flags['capture_excluded']}"
    )

    renderer = AnaglyphRenderer()
    hud = HudRenderer()
    hotkeys = GlobalHotkeys()

    frame_slot = LatestSlot()
    depth_slot = LatestSlot()
    capture_thread = CaptureThread(frame_slot, region_fn=None, target_fps=60)
    depth_thread = DepthThread(frame_slot, depth_slot, estimator, settings)
    capture_thread.start()
    depth_thread.start()

    print(
        "[anaglyph] F1: 3D | F2: res | F3: quality | F4: HUD | F5: preset | "
        "F6: sub-lock | F7: 21:9 crop | Up/Down: parallax | Left/Right: conv | R: invert | Ctrl+Q: quit"
    )

    render_meter = FpsMeter()
    last_frame_seq = 0
    last_depth_seq = 0
    frame_w, frame_h = SCREEN_W, SCREEN_H
    max_frames = int(os.environ.get("ANAGLYPH_MAX_FRAMES", "0"))
    frames = 0
    start_time = time.perf_counter()

    renderer.upload_frame(np.zeros((64, 64, 3), dtype=np.uint8))
    renderer.upload_depth(np.full((64, 64), 115, dtype=np.uint8))

    try:
        running = True
        while running:
            now = time.monotonic()
            triggered, quit_req = hotkeys.poll()
            if quit_req:
                running = False
            for action in triggered:
                msg, changed = settings.apply_action(action, estimator=estimator)
                if changed:
                    print(f"[anaglyph] {msg}")
                    hud.show_toast(now)

            pygame.event.pump()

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

            renderer.draw(settings, frame_w, frame_h, SCREEN_W, SCREEN_H)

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
