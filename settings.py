"""Persistent user settings and view-state management."""

from dataclasses import asdict, dataclass
import json
import os

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETTINGS_PATH = os.path.join(SCRIPT_DIR, "settings.json")

DEPTH_SIZES = (252, 392, 518)
DEPTH_SIZE_DEFAULT = 252

QUALITY_MODES = ("Performance", "Balanced", "Quality")
QUALITY_DEFAULT = 1  # Balanced

PRESETS = (
    ("Cinema", 0.015, 0.60),
    ("Pop-Out", 0.018, 0.35),
    ("Subtle", 0.008, 0.50),
)

MAX_SHIFT_DEFAULT = 0.013
MAX_SHIFT_STEP = 0.002
MAX_SHIFT_MIN = 0.0
MAX_SHIFT_MAX = 0.04

CONVERGENCE_DEFAULT = 0.45
CONVERGENCE_STEP = 0.05
CONVERGENCE_MIN = 0.20
CONVERGENCE_MAX = 0.80

SMOOTH_PREV_DEFAULT = 0.65


@dataclass
class Settings:
    """Persistent viewer configuration stored in settings.json."""

    max_shift: float = MAX_SHIFT_DEFAULT
    convergence: float = CONVERGENCE_DEFAULT
    smooth_prev: float = SMOOTH_PREV_DEFAULT
    quality_mode: int = QUALITY_DEFAULT
    depth_size: int = DEPTH_SIZE_DEFAULT
    invert: bool = False
    enable_3d: bool = True
    show_hud: bool = False
    subtitle_lock: bool = True
    letterbox_crop: bool = False
    preset_index: int = 0

    def clamp(self):
        self.max_shift = round(min(MAX_SHIFT_MAX, max(MAX_SHIFT_MIN, float(self.max_shift))), 3)
        self.convergence = round(min(CONVERGENCE_MAX, max(CONVERGENCE_MIN, float(self.convergence))), 2)
        self.smooth_prev = min(0.95, max(0.0, float(self.smooth_prev)))
        self.quality_mode = int(self.quality_mode) % len(QUALITY_MODES)
        self.preset_index = int(self.preset_index) % len(PRESETS)
        if int(self.depth_size) not in DEPTH_SIZES:
            self.depth_size = DEPTH_SIZE_DEFAULT
        else:
            self.depth_size = int(self.depth_size)
        self.invert = bool(self.invert)
        self.enable_3d = bool(self.enable_3d)
        self.show_hud = bool(self.show_hud)
        self.subtitle_lock = bool(self.subtitle_lock)
        self.letterbox_crop = bool(self.letterbox_crop)
        return self

    @classmethod
    def load(cls, path=SETTINGS_PATH):
        if os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
                return cls(**valid).clamp()
            except Exception as exc:
                print(f"[anaglyph] warning: failed to load {path} ({exc}); using defaults")
        return cls().clamp()

    def save(self, path=SETTINGS_PATH):
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(asdict(self), fh, indent=2)
        except Exception as exc:
            print(f"[anaglyph] warning: failed to save {path} ({exc})")

    @property
    def quality_name(self):
        return QUALITY_MODES[self.quality_mode]

    def apply_action(self, action, estimator=None):
        """Apply a named hotkey action; return (status_message, changed)."""
        if action == "f1":
            self.enable_3d = not self.enable_3d
            self.save()
            return f"3D {'ON' if self.enable_3d else 'OFF'}", True
        if action == "f2":
            if estimator is not None:
                self.depth_size = estimator.cycle_size()
            else:
                idx = DEPTH_SIZES.index(self.depth_size)
                self.depth_size = DEPTH_SIZES[(idx + 1) % len(DEPTH_SIZES)]
            self.save()
            return f"Depth {self.depth_size}x{self.depth_size}", True
        if action == "f3":
            self.quality_mode = (self.quality_mode + 1) % len(QUALITY_MODES)
            self.save()
            return f"Quality: {self.quality_name}", True
        if action == "f4":
            self.show_hud = not self.show_hud
            self.save()
            return f"HUD {'ON' if self.show_hud else 'OFF'}", True
        if action == "f5":
            self.preset_index = (self.preset_index + 1) % len(PRESETS)
            name, shift, conv = PRESETS[self.preset_index]
            self.max_shift = shift
            self.convergence = conv
            self.save()
            return f"Preset: {name} (Shift {shift:.3f}, Conv {conv:.2f})", True
        if action == "f6":
            self.subtitle_lock = not self.subtitle_lock
            self.save()
            return f"Subtitle Lock {'ON' if self.subtitle_lock else 'OFF'}", True
        if action == "f7":
            self.letterbox_crop = not self.letterbox_crop
            self.save()
            return f"21:9 Letterbox Crop {'ON' if self.letterbox_crop else 'OFF'}", True
        if action == "up":
            self.max_shift = round(min(MAX_SHIFT_MAX, self.max_shift + MAX_SHIFT_STEP), 3)
            self.save()
            return f"Parallax {self.max_shift:.3f}", True
        if action == "down":
            self.max_shift = round(max(MAX_SHIFT_MIN, self.max_shift - MAX_SHIFT_STEP), 3)
            self.save()
            return f"Parallax {self.max_shift:.3f}", True
        if action == "left":
            self.convergence = round(max(CONVERGENCE_MIN, self.convergence - CONVERGENCE_STEP), 2)
            self.save()
            return f"Convergence {self.convergence:.2f}", True
        if action == "right":
            self.convergence = round(min(CONVERGENCE_MAX, self.convergence + CONVERGENCE_STEP), 2)
            self.save()
            return f"Convergence {self.convergence:.2f}", True
        if action == "r":
            self.invert = not self.invert
            self.save()
            return f"Depth Invert {'ON' if self.invert else 'OFF'}", True
        return None, False

    def toast_banner(self, render_fps):
        """Compact 2-second auto-fading banner string."""
        return (
            f"3D: {'ON' if self.enable_3d else 'OFF'} | "
            f"Depth: {self.depth_size} | "
            f"Shift: {self.max_shift:.3f} | "
            f"Conv: {self.convergence:.2f} | "
            f"Sub: {'ON' if self.subtitle_lock else 'OFF'} | "
            f"FPS: {render_fps:.1f}"
        )
