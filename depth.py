"""ONNX Runtime CUDA FP16 Depth Anything V2 estimator with IO Binding & RGB-guided filtering."""

import glob
import os
import site
import threading
import time
import warnings

import cv2
import numpy as np

# Prepend pip-installed CUDA 12 runtime DLL directories before importing onnxruntime.
for _sp in site.getsitepackages():
    for _d in glob.glob(os.path.join(_sp, "nvidia", "*", "bin")):
        if _d not in os.environ["PATH"]:
            os.environ["PATH"] = _d + os.pathsep + os.environ["PATH"]

import onnxruntime as ort
from huggingface_hub import hf_hub_download

from core.capture import FpsMeter
from core.settings import DEPTH_SIZES, DEPTH_SIZE_DEFAULT, SMOOTH_PREV_DEFAULT

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_REPO = "onnx-community/depth-anything-v2-small"
MODEL_FILE = "onnx/model.onnx"
MODEL_DIR = os.path.join(SCRIPT_DIR, "models")
MODEL_TARGET = os.path.join(MODEL_DIR, "model.onnx")
MODEL_FP16_PATH = os.path.join(SCRIPT_DIR, "onnx", "model_fp16.onnx")

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

SCENE_CUT_DIFF = 28.0
CUT_GRID = (36, 64)
PERCENTILES = (2.0, 98.0)

GUIDED_RADIUS = 4
GUIDED_EPS = 1e-2 * 255.0 * 255.0
BILATERAL_D = 5
BILATERAL_SIGMA_COLOR = 28.0
BILATERAL_SIGMA_SPACE = 5.0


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
    """Reuse an existing local model.onnx if present, else download into models/."""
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


def ensure_fp16_model(fp32_path):
    """Generate onnx/model_fp16.onnx (keep_io_types=True) if missing; fallback to FP32."""
    if os.path.isfile(MODEL_FP16_PATH) and os.path.getsize(MODEL_FP16_PATH) > 1_000_000:
        return MODEL_FP16_PATH
    try:
        import onnx
        from onnxconverter_common import float16

        os.makedirs(os.path.dirname(MODEL_FP16_PATH), exist_ok=True)
        print(f"[anaglyph] converting {fp32_path} -> {MODEL_FP16_PATH} (FP16) ...")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = onnx.load(fp32_path)
            model_fp16 = float16.convert_float_to_float16(model, keep_io_types=True)
            onnx.save(model_fp16, MODEL_FP16_PATH)
        print(f"[anaglyph] saved FP16 model: {MODEL_FP16_PATH}")
        return MODEL_FP16_PATH
    except Exception as exc:
        print(f"[anaglyph] warning: FP16 conversion failed ({exc}); using FP32 model")
        return fp32_path


def create_session(model_path=None, use_fp16=True):
    """Create ONNX Runtime session prioritizing CUDAExecutionProvider (+ FP16)."""
    fp32_path = model_path or ensure_model()
    available = ort.get_available_providers()
    print(f"[anaglyph] ORT available providers: {available}")

    cuda_avail = "CUDAExecutionProvider" in available
    target_path = ensure_fp16_model(fp32_path) if (use_fp16 and cuda_avail) else fp32_path

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    for candidate_path in (target_path, fp32_path):
        try:
            session = ort.InferenceSession(
                candidate_path,
                sess_options=options,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            active = session.get_providers()[0]
            precision = "FP16" if candidate_path == MODEL_FP16_PATH else "FP32"
            print(f"[anaglyph] active ONNX provider: {active} ({precision})")
            return session
        except Exception as exc:
            print(f"[anaglyph] session failed for {candidate_path} ({exc})")

    session = ort.InferenceSession(
        fp32_path, sess_options=options, providers=["CPUExecutionProvider"]
    )
    print(f"[anaglyph] active ONNX provider: {session.get_providers()[0]} (FP32)")
    return session


class DepthEstimator:
    """Depth Anything V2 with IO Binding, aspect-preserving padding & RGB-guided filtering.

    Depth Anything V2 outputs inverse relative depth (larger = closer), which
    aligns with positive parallax shifting near objects toward the viewer.
    """

    def __init__(self, session, size=DEPTH_SIZE_DEFAULT, smooth_prev=SMOOTH_PREV_DEFAULT):
        self.session = session
        self.input = session.get_inputs()[0]
        self.output = session.get_outputs()[0]
        self.input_name = self.input.name
        self.output_name = self.output.name
        self.dtype = np.float16 if "float16" in self.input.type else np.float32
        self.smooth_prev = smooth_prev
        self.is_cuda = session.get_providers()[0] == "CUDAExecutionProvider"
        self.has_ximgproc = hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter")

        shape = list(self.input.shape)
        if len(shape) != 4:
            raise RuntimeError(f"Expected 4-D image input tensor, got {shape}")
        self.nchw = shape[3] != 3 or shape[1] == 3
        hw = (shape[2], shape[3]) if self.nchw else (shape[1], shape[2])
        self.fixed_hw = None
        if all(isinstance(d, int) and d > 0 for d in hw):
            self.fixed_hw = (hw[0], hw[1])
            self.sizes = [hw[0]]
            self.size = hw[0]
        else:
            self.sizes = list(DEPTH_SIZES)
            self.size = size if size in self.sizes else DEPTH_SIZE_DEFAULT

        self._lock = threading.Lock()
        self.prev = None
        self.prev_gray = None
        self.last_cut = False
        self._io_cache = {}

    def _canvas_hw(self, size):
        if self.fixed_hw:
            return self.fixed_hw
        return size, size

    def cycle_size(self):
        with self._lock:
            if len(self.sizes) < 2:
                return self.size
            idx = self.sizes.index(self.size) if self.size in self.sizes else 0
            self.size = self.sizes[(idx + 1) % len(self.sizes)]
            self.prev = None
            return self.size

    def _get_io_buffers(self, ch, cw):
        key = (ch, cw)
        cached = self._io_cache.get(key)
        if cached is not None:
            return cached

        in_shape = (1, 3, ch, cw) if self.nchw else (1, ch, cw, 3)
        in_np = np.empty(in_shape, dtype=self.dtype)
        io_binding = self.session.io_binding()
        device_type = "cuda" if self.is_cuda else "cpu"
        io_binding.bind_output(self.output_name, device_type=device_type, device_id=0)
        cached = (in_np, io_binding)
        self._io_cache[key] = cached
        return cached

    def _prepare(self, frame_bgr, size):
        ch, cw = self._canvas_hw(size)
        h, w = frame_bgr.shape[:2]
        scale = min(cw / w, ch / h)
        nw = max(1, min(cw, int(round(w * scale))))
        nh = max(1, min(ch, int(round(h * scale))))
        # Fast strided pre-subsample avoids expensive full-HD INTER_AREA on CPU.
        step_y = max(1, h // (nh * 2))
        step_x = max(1, w // (nw * 2))
        src = frame_bgr[::step_y, ::step_x] if (step_y > 1 or step_x > 1) else frame_bgr
        interp = cv2.INTER_AREA if (src.shape[1] > nw * 2) else cv2.INTER_LINEAR
        resized = cv2.resize(src, (nw, nh), interpolation=interp)

        canvas = np.zeros((ch, cw, 3), dtype=np.uint8)
        top, left = (ch - nh) // 2, (cw - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - MEAN) / STD
        in_np, io_binding = self._get_io_buffers(ch, cw)
        if self.nchw:
            in_np[0] = rgb.transpose(2, 0, 1)
        else:
            in_np[0] = rgb
        guide_gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        return in_np, io_binding, guide_gray, top, left, nh, nw, ch, cw

    def _scene_cut(self, guide_gray):
        small = cv2.resize(guide_gray, (CUT_GRID[1], CUT_GRID[0]), interpolation=cv2.INTER_AREA)
        prev_gray = self.prev_gray
        self.prev_gray = small
        if prev_gray is None or prev_gray.shape != small.shape:
            return True
        return float(cv2.absdiff(small, prev_gray).mean()) > SCENE_CUT_DIFF

    def _infer(self, in_np, io_binding):
        if self.is_cuda:
            in_ort = ort.OrtValue.ortvalue_from_numpy(in_np, "cuda", 0)
            io_binding.bind_ortvalue_input(self.input_name, in_ort)
            self.session.run_with_iobinding(io_binding)
            return io_binding.copy_outputs_to_cpu()[0]
        io_binding.bind_cpu_input(self.input_name, in_np)
        self.session.run_with_iobinding(io_binding)
        return io_binding.copy_outputs_to_cpu()[0]

    def run(self, frame_bgr, apply_edge_filter=True, letterbox_crop=False):
        with self._lock:
            target_size = self.size

        if letterbox_crop and frame_bgr.shape[0] >= 16:
            h = frame_bgr.shape[0]
            bar = int(round(h * 0.125))
            work_frame = frame_bgr[bar:h - bar]
        else:
            work_frame = frame_bgr

        in_np, io_binding, guide_gray, top, left, nh, nw, ch, cw = self._prepare(
            work_frame, target_size
        )
        try:
            raw_out = self._infer(in_np, io_binding)
        except Exception as exc:
            if target_size == DEPTH_SIZE_DEFAULT:
                raise
            print(f"[anaglyph] depth {target_size}px failed ({exc}); reverting to {DEPTH_SIZE_DEFAULT}px")
            with self._lock:
                if target_size in self.sizes:
                    self.sizes.remove(target_size)
                self.size = DEPTH_SIZE_DEFAULT
                self.prev = None
            return self.run(
                frame_bgr,
                apply_edge_filter=apply_edge_filter,
                letterbox_crop=letterbox_crop,
            )

        depth = np.squeeze(np.asarray(raw_out, dtype=np.float32))
        if depth.ndim != 2:
            depth = depth.reshape(depth.shape[-2], depth.shape[-1])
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
            normalized = np.clip((active - lo) * (255.0 / span), 0.0, 255.0).astype(np.float32)

        cut = self._scene_cut(guide_gray)
        self.last_cut = cut
        with self._lock:
            if self.prev is not None and self.prev.shape == normalized.shape and not cut:
                normalized = (
                    self.smooth_prev * self.prev
                    + (1.0 - self.smooth_prev) * normalized
                )
            if apply_edge_filter:
                if self.has_ximgproc:
                    normalized = cv2.ximgproc.guidedFilter(
                        guide=guide_gray,
                        src=normalized,
                        radius=GUIDED_RADIUS,
                        eps=GUIDED_EPS,
                    )
                else:
                    normalized = cv2.bilateralFilter(
                        normalized, BILATERAL_D, BILATERAL_SIGMA_COLOR, BILATERAL_SIGMA_SPACE
                    )
            self.prev = normalized
            out_u8 = np.clip(self.prev, 0.0, 255.0).astype(np.uint8)
            if letterbox_crop:
                pad_h = max(1, int(round(out_u8.shape[0] * (0.125 / 0.75))))
                pad = np.full((pad_h, out_u8.shape[1]), 128, dtype=np.uint8)
                out_u8 = np.vstack((pad, out_u8, pad))
            return out_u8

    __call__ = run


class DepthThread(threading.Thread):
    """Thread 2: consumes latest captured frame and publishes latest depth map."""

    def __init__(self, frame_slot, depth_slot, estimator, settings):
        super().__init__(name="DepthThread", daemon=True)
        self.frame_slot = frame_slot
        self.depth_slot = depth_slot
        self.estimator = estimator
        self.settings = settings
        self.fps_meter = FpsMeter()
        self.latency_ms = 0.0
        self._stop_event = threading.Event()
        self._last_seq = 0

    def stop(self):
        self._stop_event.set()

    @property
    def fps(self):
        return self.fps_meter.fps

    def run(self):
        while not self._stop_event.is_set():
            frame, seq = self.frame_slot.get_if_new(self._last_seq)
            if frame is None:
                time.sleep(0.001)
                continue
            self._last_seq = seq
            t0 = time.perf_counter()
            apply_edge_filter = self.settings.quality_mode >= 1
            depth_u8 = self.estimator.run(
                frame,
                apply_edge_filter=apply_edge_filter,
                letterbox_crop=self.settings.letterbox_crop,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.latency_ms = (
                dt_ms if self.latency_ms == 0.0 else 0.8 * self.latency_ms + 0.2 * dt_ms
            )
            self.depth_slot.put(depth_u8)
            self.fps_meter.tick()
