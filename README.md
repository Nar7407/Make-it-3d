# Make-it-3d
Real-time, GPU-accelerated 2D-to-3D red/cyan Dubois anaglyph viewer for Windows using Depth Anything V2 (ONNX Runtime FP16/CUDA), DXGI capture, and OpenGL 3.3.
# Real-Time AI 2D-to-3D Red/Cyan Anaglyph Viewer

A low-latency, GPU-accelerated 2D-to-3D stereoscopic converter for Windows that transforms live desktop content, local videos, and VirtualBox streams into **red/cyan Dubois anaglyph 3D** in real time.

Built with **Depth Anything V2 Small (FP16 ONNX + CUDA IO Binding)**, **DXGI/WinRT screen capture (`dxcam`)**, and **OpenGL 3.3 Core shaders** across a decoupled 3-thread pipeline.

---

## Features

- **Real-Time AI Depth Estimation (~55 FPS on RTX 4050):** Runs `Depth Anything V2 Small` in half-precision (`FP16`) with ONNX Runtime CUDA I/O binding, aspect-ratio-preserving padding, and automatic model download.
- **3-Thread Decoupled GPU Pipeline:** Separates screen capture (~60 FPS), AI depth inference (~55 FPS at `252×252`), and OpenGL rendering (90–144 FPS) using single-slot latest-frame buffers so rendering never stalls on inference.
- **Dubois Red/Cyan Anaglyph Rendering:** Minimizes color ghosting and retinal rivalry using Dubois color matrices, adjustable parallax strength, zero-parallax convergence plane control, and multi-tap disocclusion hole-filling.
- **Edge-Aligned Depth & Scene-Cut Detection:** Uses RGB-guided filtering (`cv2.ximgproc.guidedFilter`) to snap depth boundaries onto sharp object edges, percentile depth normalization, and automatic scene-cut resets to eliminate depth lag across camera cuts.
- **Two Dedicated Viewing Modes:**
  - `anaglyph_desktop.py`: Click-through (`WS_EX_LAYERED | WS_EX_TRANSPARENT`), capture-excluded (`WDA_EXCLUDEFROMCAPTURE`) fullscreen Windows overlay.
  - `anaglyph_vm.py`: Dynamically tracks and crops the client area of a VirtualBox VM window (`LinuxStream` by default) to render DRM-protected web streams in fullscreen 3D without extra capture hardware.
- **Viewing Comfort Tools:** Includes viewing presets (`Cinema`, `Pop-Out`, `Subtle`), bottom subtitle plane locking (`F6`), 21:9 letterbox black-bar cropping (`F7`), and persistent `settings.json` preferences.

---

## Architecture

```text
red Cyan 3d/
├── core/
│   ├── capture.py         # Thread 1: High-FPS dxcam (WinRT/DXGI) & mss capture
│   ├── depth.py           # Thread 2: FP16 ONNX Depth Anything V2 + guided filtering
│   ├── renderer.py        # Thread 3: OpenGL 3.3 anaglyph & HUD overlay renderer
│   ├── hotkeys.py         # Global Win32 & Pygame edge-detected hotkey handlers
│   └── settings.py        # Persistent JSON config and preset management
├── shaders/
│   ├── fullscreen.vert    # Fullscreen quad vertex shader
│   └── anaglyph.frag      # Dubois anaglyph, convergence, subtitle lock & hole-filling
├── anaglyph_desktop.py    # Fullscreen click-through Windows desktop overlay
├── anaglyph_vm.py         # VirtualBox client-area targeted 3D viewer
├── Start_3D_Desktop.bat   # One-click desktop overlay launcher
└── Start_3D_VirtualBox.bat# One-click VirtualBox viewer launcher
