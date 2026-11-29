Real-Time AI 2D-to-3D Red/Cyan Anaglyph Viewer
A low-latency, GPU-accelerated stereoscopic viewer for Windows. It
converts desktop content, local videos, and supported VirtualBox video
streams into red/cyan Dubois anaglyph 3D in real time.

The project uses Depth Anything V2 Small (FP16 ONNX), ONNX Runtime
with CUDA I/O Binding, DXGI/WinRT screen capture via dxcam, and
OpenGL 3.3 Core shaders. Its capture, depth-inference, and rendering
stages run in a decoupled three-thread pipeline.
Hardware tested: HP Victus laptop with an NVIDIA RTX 4050 GPU at
1920×1080. Performance will vary with hardware, capture backend,
inference resolution, and scene complexity.

Features
- Real-time AI depth estimation: Depth Anything V2 Small runs in
  FP16 using ONNX Runtime CUDA I/O Binding. Input preprocessing
  preserves aspect ratio with padding, and model files are downloaded
  automatically on first launch.
- Decoupled three-thread pipeline: Screen capture, AI depth
  inference, and OpenGL rendering run independently using single-slot
  latest-frame buffers. This prevents a slow inference frame from
  blocking rendering.
- Dubois red/cyan anaglyph rendering: Uses Dubois color matrices
  to reduce color ghosting and retinal rivalry, with adjustable
  parallax, a movable zero-parallax convergence plane, and multi-tap
  disocclusion hole filling.
- Depth refinement: RGB-guided filtering aligns depth boundaries
  with image edges. Percentile-based depth normalization and scene-cut
  detection help reduce depth lag after camera cuts.
- Two viewing modes:
  - anaglyph_desktop.py --- click-through, fullscreen Windows
    desktop overlay.
  - anaglyph_vm.py --- tracks and crops the client area of a
    VirtualBox VM window (default title: LinuxStream).
- Viewing comfort controls: Cinema, Pop-Out, and Subtle presets;
  subtitle plane locking; 21:9 letterbox cropping; and persistent
  settings.
- GPU fallback: The application can fall back to CPU inference if
  CUDA is unavailable, though performance may be substantially lower.
Project Structure
red Cyan 3d/
├── core/
│   ├── capture.py           # dxcam capture and mss fallback
│   ├── depth.py              # FP16 ONNX depth estimation and guided filtering
│   ├── renderer.py           # OpenGL 3.3 anaglyph and HUD renderer
│   ├── hotkeys.py            # Global Win32 and Pygame hotkeys
│   └── settings.py           # Persistent JSON settings and presets
├── shaders/
│   ├── fullscreen.vert       # Fullscreen quad vertex shader
│   └── anaglyph.frag         # Dubois anaglyph, convergence, subtitle lock, hole filling
├── onnx/                     # Downloaded/generated model files (not committed)
├── anaglyph_desktop.py       # Desktop overlay mode
├── anaglyph_vm.py            # VirtualBox viewer mode
├── Start_3D_Desktop.bat      # Desktop mode launcher
├── Start_3D_VirtualBox.bat   # VirtualBox mode launcher
├── settings.json             # Local preferences (not committed)
└── .gitignore
Requirements
Windows host
- Windows 10 (build 2004 or later) or Windows 11, 64-bit
- Python 3.12 or later
- NVIDIA GPU with CUDA 12 support recommended
- Standard red/left and cyan/right anaglyph 3D glasses
The project was tested with an NVIDIA RTX 4050 Laptop GPU. CPU inference
may work when CUDA is unavailable, but it is not the intended
performance configuration.
Python dependencies
Open PowerShell or Command Prompt in the project directory and install:
pip install numpy opencv-contrib-python onnxruntime-gpu==1.22.0 onnxconverter-common pygame PyOpenGL huggingface_hub dxcam mss pygetwindow pywin32
CUDA / ONNX Runtime compatibility
The supplied setup targets ONNX Runtime GPU 1.22.0 with CUDA 12.
Keep it paired with compatible CUDA 12 runtime libraries, including the
relevant NVIDIA CUDA, cuDNN, cuBLAS, and cuFFT wheels.

Newer ONNX Runtime GPU builds may target a different CUDA major version.
A CUDA/runtime mismatch can cause ONNX Runtime to fall back to CPU
execution, resulting in much lower performance. Check the ONNX Runtime
provider list and installed CUDA libraries if GPU inference is not being
used.
Installation and First Launch
1. Install Python 3.12+ and the dependencies listed above.
2. Open a terminal in the project root.
3. Start either viewer using the commands below or the supplied .bat
   launchers.
4. On first launch, the application downloads the Depth Anything V2
   Small ONNX model to onnx/model.onnx (approximately 99 MB).
5. The application converts it to onnx/model_fp16.onnx (approximately
   50.7 MB) for FP16 inference.
Model files are generated locally and should not be committed to Git.
Running the Viewer
Mode A: Windows desktop overlay
Use this mode for local media players, desktop applications, YouTube,
and other content that the Windows capture backend can capture.

Double-click:
Start_3D_Desktop.bat
Or run:
python anaglyph_desktop.py
The desktop viewer creates a fullscreen, click-through overlay. Its
capture-exclusion behavior is intended to prevent the viewer from
capturing its own overlay and creating a feedback loop.
Mode B: VirtualBox window viewer
Use this mode when you want to process the visible client area of a
VirtualBox VM window.
1. Create and start a VirtualBox VM named LinuxStream.
2. Keep the VirtualBox window visible and do not minimize it.
3. Inside the VM, open the video in a browser and start playback.
4. Fullscreen the video inside the browser, but keep the VirtualBox
   application itself in normal or maximized window mode.
5. Double-click:
Start_3D_VirtualBox.bat
Or run:
python anaglyph_vm.py
The viewer looks for a VirtualBox window titled LinuxStream by
default. If your VM window has a different title, update WINDOW_TITLE
in anaglyph_vm.py.

VirtualBox display recommendation: Set video memory to 128 MB and
leave Enable 3D Acceleration unchecked if it causes black frames or
capture artifacts.

Protected-content note: Streaming services apply their own DRM and
capture restrictions. This project does not guarantee capture of
protected video, and you should use it only with content and capture
methods you are authorized to use. A virtual machine or different
capture backend does not guarantee that DRM restrictions will be
removed.
Optional Linux Mint VM setup
The original test configuration used Linux Mint XFCE in VirtualBox:
- VM name: LinuxStream
- Memory: 4096 MB
- CPUs: 4
- Virtual disk: 25 GB on SSD
- Video memory: 128 MB
- 3D Acceleration: disabled
To install Google Chrome inside a Debian/Ubuntu-based Linux Mint VM:
wget https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb
sudo apt update
sudo apt install -y ./google-chrome-stable_current_amd64.deb
rm google-chrome-stable_current_amd64.deb
If you use the VM's shared clipboard, enable Devices → Shared
Clipboard → Bidirectional in the VirtualBox window menu.
Keyboard Controls
  Key                                 Action
  F1                                Toggle 3D / 2D passthrough

  F2                                Cycle AI inference resolution:
252×252, 392×392, 518×518

  F3                                Cycle reconstruction quality:
Performance, Balanced, Quality

  F4                                Toggle FPS and latency monitor

  F5                                Cycle viewing presets: Cinema,
Pop-Out, Subtle

  F6                                Toggle subtitle plane lock (keeps
bottom subtitles at zero parallax)

  F7                                Toggle 21:9 cinema letterbox
black-bar cropping

  Up / Down                       Increase / decrease parallax
strength (0.00--0.04)

  Left / Right                    Shift the zero-parallax convergence
plane (0.20--0.80)

  R                                 Invert depth direction

  Ctrl + Q                          Exit desktop mode
Esc / Q                         Exit VM mode
Exact behavior can depend on the active viewer mode.
Performance Benchmarks
Reported measurements from an HP Victus with an RTX 4050 Laptop GPU at
1080p:
  Pipeline stage                                     Reported performance
  Screen capture (dxcam,                                     ~59.8 FPS
WinRT)                         

  AI depth inference (252×252,              ~55.1 FPS (~18.15 ms/frame)
FP16, I/O Binding)             
OpenGL anaglyph rendering                                   98--124 FPS
These are observed component rates, not a guarantee of end-to-end
displayed FPS. Actual performance depends on the machine, capture
backend, selected inference resolution, and workload.
Troubleshooting
  Symptom                                              Likely cause            Suggested fix
  VirtualBox window titled "LinuxStream" not found   VM is off, minimized,   Start the VM, keep its
or has a different      window visible, and
window title            check window titles
with the command below.
Update WINDOW_TITLE
in anaglyph_vm.py if
required.

  Overlay does not cover the full screen               Windows DPI scaling or  Exit VirtualBox's
VirtualBox fullscreen   Host+F fullscreen mode
mode                    (Right Ctrl + F),
maximize its normal
window, and fullscreen
the video inside the
browser. Ensure process
DPI awareness is
configured at startup.

  Black screen in the viewer                           Capture restrictions,   Test with ordinary,
protected content, or   unprotected content. In
VirtualBox 3D           VirtualBox, try
acceleration            disabling Enable 3D
Acceleration.

  Low FPS or CPU execution provider                    CUDA/runtime version    Use a compatible ONNX
mismatch or slower      Runtime GPU build and
mss capture fallback  CUDA 12 libraries.
Confirm that dxcam
and the WinRT capture
backend are available.

  Red/cyan feedback loop                               Overlay capture         Use a supported Windows
exclusion is            build (Windows 10 2004+
unavailable or          or Windows 11) and
unsupported             verify capture
exclusion. The VM
viewer is another mode
to test.

  Double edges or eye strain                           Parallax is too strong  Press F5 for the
or subtitles have depth Cinema preset, press
distortion              Down to reduce
parallax, and enable
subtitle lock with
F6.

  Clipboard does not work in the VM                    VirtualBox shared       Enable Devices →
clipboard is disabled   Shared Clipboard →
Bidirectional.
Git push rejected because of large model files       ONNX weights were       Add model files to
staged for commit       .gitignore and remove
any already-staged
model weights from
Git's index.
To inspect visible Windows window titles:
python -c "import pygetwindow as gw; print([w.title for w in gw.getAllWindows() if w.title])"
Git Setup
Add a .gitignore file in the project root:
__pycache__/
*.py[cod]
onnx/*.onnx
models/*.onnx
settings.json
Then commit and push:
git add .
git commit -m "feat: add real-time CUDA/OpenGL 2D-to-3D Dubois anaglyph viewers"
git push
If model files were already tracked, remove them from the Git index
(without deleting local copies) before committing:
git rm --cached onnx/*.onnx
Technical Notes
- Capture: core/capture.py uses dxcam for high-frame-rate
  capture and mss as a fallback.
- Depth: core/depth.py handles ONNX model loading, FP16
  inference, preprocessing, and guided filtering.
- Rendering: core/renderer.py and shaders/anaglyph.frag
  implement the OpenGL anaglyph output and HUD.
- Hotkeys: core/hotkeys.py handles global Windows and Pygame
  keyboard controls.
- Settings: core/settings.py manages presets and persistent
  configuration in settings.json.
Limitations
- Depth estimation is inferred from a 2D image; it is not equivalent
  to native stereoscopic footage or a physically accurate 3D scene.
- Fast motion, thin objects, transparent surfaces, occlusions, and
  scene cuts can produce depth artifacts.
- Anaglyph color separation depends on the glasses and display. Some
  color ghosting and brightness loss may remain.
- GPU performance and capture compatibility vary by Windows version,
  drivers, and hardware.
- Protected video may be unavailable to desktop capture due to DRM or
  platform restrictions.
License
No license information was provided with the project description. Add a
LICENSE file before distributing the project if you intend to make its
reuse terms explicit.
