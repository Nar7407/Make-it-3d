"""High-FPS screen & window-region capture thread with DXCam (WinRT/DXGI) + MSS fallback."""

import threading
import time

import cv2
import mss
import numpy as np

try:
    import dxcam
except Exception:
    dxcam = None

SCREEN_W, SCREEN_H = 1920, 1080


class FpsMeter:
    """Thread-safe sliding-window FPS counter."""

    def __init__(self, window=0.5):
        self.window = window
        self._lock = threading.Lock()
        self._frames = 0
        self._t0 = time.perf_counter()
        self._fps = 0.0

    def tick(self):
        with self._lock:
            self._frames += 1
            now = time.perf_counter()
            spent = now - self._t0
            if spent >= self.window:
                self._fps = self._frames / spent
                self._frames = 0
                self._t0 = now
            return self._fps

    @property
    def fps(self):
        with self._lock:
            return self._fps


class LatestSlot:
    """Thread-safe single-slot buffer that always keeps only the newest item."""

    def __init__(self):
        self._lock = threading.Lock()
        self._seq = 0
        self._value = None

    def put(self, value):
        with self._lock:
            self._seq += 1
            self._value = value
            return self._seq

    def get_if_new(self, last_seq):
        with self._lock:
            if self._value is None or self._seq == last_seq:
                return None, last_seq
            return self._value, self._seq

    def get(self):
        with self._lock:
            return self._value, self._seq


class DXCamCapture:
    """dxcam running its own 60 fps capture thread into a ring buffer."""

    def __init__(self, camera, backend):
        self.camera = camera
        self.backend = backend
        self.misses = 0

    def grab(self):
        frame = self.camera.get_latest_frame()
        if frame is None:
            self.misses += 1
            if self.misses > 120:
                raise RuntimeError("dxcam stopped delivering frames")
            return None
        self.misses = 0
        return frame

    def close(self):
        for step in (self.camera.stop, self.camera.release):
            try:
                step()
            except Exception:
                pass


class MssCapture:
    """GDI fallback via mss."""

    def __init__(self):
        self.sct = mss.mss()
        self.monitor = next(
            (m for m in self.sct.monitors if m.get("is_primary")), self.sct.monitors[1]
        )
        print(
            f"[anaglyph] capture: mss (GDI fallback) "
            f"{self.monitor['width']}x{self.monitor['height']}"
        )

    def grab(self, region=None):
        target = region or self.monitor
        raw = np.asarray(self.sct.grab(target))
        return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)

    def close(self):
        self.sct.close()


def _start_dxcam(backend):
    camera = dxcam.create(output_idx=0, output_color="BGR", backend=backend)
    try:
        camera.start(target_fps=60, video_mode=True)
        deadline = time.perf_counter() + 3.0
        while time.perf_counter() < deadline:
            frame = camera.get_latest_frame()
            if frame is not None:
                print(
                    f"[anaglyph] capture: dxcam {backend} "
                    f"{frame.shape[1]}x{frame.shape[0]} @60fps"
                )
                return DXCamCapture(camera, backend)
            time.sleep(0.01)
        raise RuntimeError("no frames within 3 s")
    except BaseException:
        for step in (camera.stop, camera.release):
            try:
                step()
            except Exception:
                pass
        raise


def create_capture():
    """60 fps video-mode capture: WinRT first (Optimus-safe), then DXGI, then mss."""
    if dxcam is not None:
        for backend in ("winrt", "dxgi"):
            try:
                return _start_dxcam(backend)
            except Exception as exc:
                print(f"[anaglyph] dxcam {backend} unavailable: {exc}")
    return MssCapture()


def _crop_clamped(frame, region):
    fh, fw = frame.shape[:2]
    left = max(0, min(int(region["left"]), fw - 1))
    top = max(0, min(int(region["top"]), fh - 1))
    right = max(left + 1, min(left + int(region["width"]), fw))
    bottom = max(top + 1, min(top + int(region["height"]), fh))
    return np.ascontiguousarray(frame[top:bottom, left:right])


class CaptureThread(threading.Thread):
    """Thread 1: captures desktop or clamped window region at up to 60 FPS."""

    def __init__(self, frame_slot, region_fn=None, target_fps=60):
        super().__init__(name="CaptureThread", daemon=True)
        self.frame_slot = frame_slot
        self.region_fn = region_fn
        self.min_interval = 1.0 / max(1, target_fps)
        self.fps_meter = FpsMeter()
        self.paused = False
        self.backend_name = "init"
        self._stop_event = threading.Event()
        self._capture = None

    def stop(self):
        self._stop_event.set()

    @property
    def fps(self):
        return self.fps_meter.fps

    def run(self):
        self._capture = create_capture()
        if isinstance(self._capture, DXCamCapture):
            self.backend_name = f"dxcam:{self._capture.backend}"
        else:
            self.backend_name = "mss"

        try:
            while not self._stop_event.is_set():
                t_start = time.perf_counter()
                region = None
                if self.region_fn is not None:
                    region = self.region_fn()
                    if region is None:
                        self.paused = True
                        time.sleep(0.05)
                        continue
                self.paused = False

                try:
                    if isinstance(self._capture, DXCamCapture):
                        frame = self._capture.grab()
                        if frame is not None and region is not None:
                            frame = _crop_clamped(frame, region)
                    else:
                        frame = self._capture.grab(region=region)
                except Exception as exc:
                    print(f"[anaglyph] capture error ({exc}); switching to mss fallback")
                    self._capture.close()
                    self._capture = MssCapture()
                    self.backend_name = "mss"
                    continue

                if frame is not None:
                    self.frame_slot.put(frame)
                    self.fps_meter.tick()

                spent = time.perf_counter() - t_start
                if spent < self.min_interval and isinstance(self._capture, MssCapture):
                    time.sleep(self.min_interval - spent)
        finally:
            if self._capture is not None:
                self._capture.close()
