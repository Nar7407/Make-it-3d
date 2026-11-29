"""Global Win32 hotkey edge-detection and shared Pygame key mapping."""

import ctypes
import pygame

VK = {
    "f1": 0x70,
    "f2": 0x71,
    "f3": 0x72,
    "f4": 0x73,
    "f5": 0x74,
    "f6": 0x75,
    "f7": 0x76,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "r": 0x52,
    "q": 0x51,
    "ctrl": 0x11,
}

PYGAME_KEY_MAP = {
    pygame.K_F1: "f1",
    pygame.K_F2: "f2",
    pygame.K_F3: "f3",
    pygame.K_F4: "f4",
    pygame.K_F5: "f5",
    pygame.K_F6: "f6",
    pygame.K_F7: "f7",
    pygame.K_UP: "up",
    pygame.K_DOWN: "down",
    pygame.K_LEFT: "left",
    pygame.K_RIGHT: "right",
    pygame.K_r: "r",
}


def key_down(vk):
    """True while a Windows virtual-key code is held, even when unfocused."""
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)


class GlobalHotkeys:
    """Edge-triggered global hotkey reader using GetAsyncKeyState."""

    def __init__(self):
        self._prev = {name: False for name in VK}

    def poll(self):
        """Return (triggered_actions_list, quit_requested)."""
        curr = {name: key_down(vk) for name, vk in VK.items()}
        triggered = []
        for name in ("f1", "f2", "f3", "f4", "f5", "f6", "f7", "up", "down", "left", "right", "r"):
            if curr[name] and not self._prev[name]:
                triggered.append(name)
        quit_req = curr["q"] and not self._prev["q"] and curr["ctrl"]
        self._prev = curr
        return triggered, quit_req
