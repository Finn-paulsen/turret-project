# Facility Face Recognition

> **A local, camera-based facility face-recognition game module.**
> *The bundled facility link is a file-backed in-game adapter that can be replaced by the host game's own data layer.*

---

## 📖 Table of Contents
- [Features](#-features)
- [Prerequisites](#-prerequisites)
- [Installation & Setup](#-installation--setup)
- [Usage](#-usage)
- [Controls](#-controls)
- [Registering a Trusted Identity](#-registering-a-trusted-identity)
- [Modes & Aim Points](#-modes--aim-points)
- [HUD Reference](#-hud-reference)
- [Safe Zones](#-safe-zones)
- [What Gets Saved](#-what-gets-saved)
- [Project Structure](#-project-structure)
- [Troubleshooting](#-troubleshooting)
- [Technical Details](#-technical-details)

---

## ✨ Features

- **Real face check** — Access needs a match with the locally stored face samples plus a liveness check (a blink and head movement). Anyone else is shown as `UNKNOWN` and denied. `PIN` mode asks for the PIN on top.
- **Local profiles** — `--profile NAME` switches to or creates a profile with its own face, PIN and ID card.
- **Live camera + real landmarks** — MediaPipe Face Landmarker processes the camera feed and supplies the mesh plus the liveness signals (blink, motion, head tilt).
- **Improved face registration** — Forward, left, right, up and down samples are quality-scored, held steady and stored as a trusted gallery so re-registration improves matching rather than replacing it.
- **Expression telemetry** — Smile, brow, jaw and eye-widening blendshapes are combined into readable in-game states such as `NEUTRAL`, `POSITIVE`, `ALERT` and `SURPRISED`.
- **Digital ID card + permission link** — After registration, the module can build a card from the live portrait, compare the active profile against the employee template, transfer the selected permissions and import the resulting record into the local facility database.
- **Replaceable database adapter** — `src/local_database.py` isolates file-backed storage behind `FacilityDatabase`, so the game can later provide its own repository without touching the HUD.
- **Privacy by design** — Camera frames are processed locally. Face samples (128 numbers each) are stored in `data/face_gallery.json`, which Git ignores.

- **🎯 Keypoint-Driven Targeting** — Aims at specific body parts (forehead, chest, knees) using YOLOv11 pose keypoints, not just bbox centers. Each mode has a fallback chain that degrades gracefully when keypoints are occluded.
- **🤖 MediaPipe Face Mesh** — 478-landmark Iron Man-style HUD overlay. Runs only when a target is locked to keep the idle frame budget low.
- **🔑 Persistent Identity (PID)** — Async face encoding via dlib ResNet-34. Tracks get a stable `ID-NN` after a few frames so a person re-entering the frame keeps their identity. Registered VIPs (e.g. `COMMANDER`) take precedence with a stricter match threshold.
- **⚙️ PID-Controlled Turret** — Two-axis simulated gimbal with anti-windup integral clamping and per-target state reset.
- **🛡️ Safe Zones** — Configurable normalized rectangles where targets are visible but never selected.
- **📸 Auto-Snapshots** — When a new stable identity is seen with high confidence, the rendered frame is saved.

---

## 💻 Prerequisites

- **OS**: macOS (Apple Silicon/Intel), Windows, or Linux.
- **Python**: 3.10+ (verified on 3.11).
- **Hardware**: Webcam capable of 1920×1080 at 30 FPS. The app opens index 0 by default.
- **CPU**: Modern multi-core. Apple Silicon M-series handles 1080p at ~25–30 FPS comfortably.

---

## 🚀 Installation & Setup

### 1. Clone

```bash
git clone <repository-url>
cd turret-project
```

### 2. Virtual environment (must be named `test-env`)

The repo's `.gitignore` and CLAUDE conventions expect this exact name.

```bash
python3 -m venv test-env
source test-env/bin/activate          # macOS/Linux
# .\test-env\Scripts\activate         # Windows PowerShell
```

### 3. (Windows only) Install CMake + Visual Studio Build Tools

`dlib` ships without prebuilt wheels for some Python versions and must compile from source. See [ERROR.md](ERROR.md) for the step-by-step. macOS users need `brew install cmake boost`.

### 4. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 5. Download the MediaPipe Face Landmarker model

This is **required** before first run and is gitignored.

```bash
curl -L -o face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
curl -L -o gesture_recognizer.task https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task
```

`yolo11n-pose.pt` downloads automatically on first run.

---

## 🎮 Usage

```bash
python main.py
```

For reproducible terminal configuration, use for example:

```bash
python main.py --auth-mode FACE --database data/facility_database.json \
  --match-tolerance 0.60 --trusted-tolerance 0.50 --session night-shift --no-prompt
```

Available startup parameters include `--camera`, `--width`, `--height`, `--yolo-size`,
`--auth-mode FACE|PIN`, `--database`, `--match-tolerance`, `--trusted-tolerance`,
`--session`, `--profile`, `--reset-face`, `--debug` and `--no-prompt`. In interactive mode the terminal asks for
the same values and shows the current defaults.

Before the camera starts, the terminal asks for camera index, capture resolution,
YOLO inference size, session label, authentication mode, facility database path and
recognition tolerances. Press Enter at any prompt to keep its displayed default.
In `FACE` mode, registration starts the profile workflow without a PIN; `PIN` mode
keeps the optional local PIN step in the OpenCV window.

A window titled **"Facility Face Recognition"** opens. **Click the window** to give it keyboard focus before pressing keys — OpenCV doesn't capture input unless its window is focused.

The app boots in **AUTO mode** with **aim mode 2 (UPPER_BODY)**.

The access rules are covered by tests that need no camera or models: `pip install pytest`, then `pytest`. The display window must be visible for the main loop to run.

---

## ⌨️ Controls

| Key   | Action                       | Notes                                                                 |
| :---: | :--------------------------- | :-------------------------------------------------------------------- |
| `1`   | Aim mode → **HEAD**          | Forehead via eyes+nose vector with multi-tier fallback.               |
| `2`   | Aim mode → **UPPER_BODY**    | Default. Shoulder midpoint + 5% bbox-height for chest.                |
| `3`   | Aim mode → **NON_LETHAL**    | Knee midpoint, falling back to hips→feet halfway.                     |
| `m`   | Toggle **AUTO ↔ MANUAL**     | Switching to manual locks onto the current primary.                   |
| `TAB` | Cycle target (manual only)   | Cycles through visible `yolo_id`s. Safe-zone targets are skipped.     |
| `r`   | Start face registration | Press once; follow the on-screen forward, left, right, up, and down poses. |
| `ESC` | Cancel face registration | Stops the active local registration scan. |
| `p`   | Toggle PIN entry | Only in `PIN` mode; Enter verifies locally. |
| `c`   | Compare permissions | Opens a read-only active-profile/source-profile matrix. |
| `u`   | Import ID card | Re-imports the current card into the configured facility database. |
| `i`   | Toggle digital ID card | Shows the registered user's active profile card. |
| `q`   | Quit                         | Cleanly releases camera and closes the window.                        |

After successful face registration, `FACE` mode starts the visible profile workflow automatically. It loads the employee source profile, shows the permission matrix, transfers the configured access profile, creates the ID card and imports it into the configured facility database. In `PIN` mode, press `p`, enter the existing profile PIN, and press Enter first.

---

## 🆔 Registering the Local User

Registration collects several face samples for the active profile and stores them locally. Once a profile has a face, only that person can add samples. To replace it, start with `--reset-face`. Only register people who agree to it.

**Procedure:**

1. Stand alone in front of the camera so you are the primary target (look for the red `[ENGAGED]` bracket).
2. Press `r` once. The scanning UI remains open while the sequence is active.
3. Hold each requested pose until it is captured: face forward, left, right, up, then down. Each pose requires roughly 1.2 seconds of stable landmark tracking, so the complete sequence takes noticeably longer than a simple timer.
4. Watch for one of:
   - **`FINALIZING…`** (cyan): scanning is done, the encoder is still processing the last few samples. Wait 1–2 seconds.
    - **`REGISTERED`** (green): success. Console prints `[SYSTEM] Registered primary_user with N local face samples.`
    - **`MOVE CLOSER`** or **`CENTER FACE`**: improve the scan framing before continuing.
5. After the success confirmation, the local gallery is refreshed so the current track can be re-evaluated as `primary_user`. Press `Esc` to cancel an active scan.

**Re-registration appends to the gallery** (capped at 10 samples) and improves matching. It is refused for any other face.

**Privacy:** profile, PIN hash, ID card, portrait and access log stay on your machine. Git ignores everything in `data/` except the neutral templates; `primary_user.json` and `facility_database.json` are created from their `*.example.json` files on first start. In `PIN` mode the first PIN you enter (4–8 digits) becomes your local PIN.

**Persistence:** profile, card, face samples and facility record are written to `data/`. Session IDs of unregistered people (`ID-NN`) stay in memory only.

---

## 🎯 Modes & Aim Points

The active aim mode determines where the crosshair lands on each target. All modes use YOLO keypoint confidence (≥ 0.5) to gate which keypoints count as valid.

### Mode 1 — HEAD (Forehead)

1. Both eyes valid + nose valid AND eyes above nose → forehead via `eye_midpoint + 1.2 × (eye_midpoint - nose)`.
2. Both eyes valid only → `eye_midpoint - 0.8 × eye_distance` upward.
3. Nose only → 15% bbox-height above the nose.
4. No facial keypoints → top 8% of bbox.

The "eyes above nose" check protects against the head being tilted backward (which would otherwise extrapolate the aim point downward).

### Mode 2 — UPPER_BODY (Chest)

1. Both shoulders valid → shoulder midpoint + 5% bbox-height down.
2. Otherwise → 35% down from bbox top.

### Mode 3 — NON_LETHAL (Legs)

1. Both knees valid → knee midpoint.
2. Both hips valid → halfway from hips to bbox bottom.
3. Otherwise → 75% down from bbox top.

---

## 🖥️ HUD Reference

| Element                                | Meaning                                                                                       |
| -------------------------------------- | --------------------------------------------------------------------------------------------- |
| **Yellow box**                         | Tracked person, not currently locked.                                                         |
| **Red box + `[ENGAGED]`**              | Current primary lock.                                                                         |
| **Orange box + `[SAFE]`**              | In a safe zone — never selectable, even in manual mode.                                       |
| **Red dot inside each bbox**           | Computed aim point for the active aim mode.                                                   |
| **Blue dot inside each bbox**          | Safety check point (bbox center) — confirms why someone is/isn't in a safe zone.              |
| **Sci-fi crosshair (center)**          | Simulated turret aim. Cyan rotating ring when scanning, red bracket when locked.              |
| **Green line**                         | From frame center to locked target's aim point — visualizes the lock vector.                  |
| **Right panel — `TURRET CONTROL SYS`** | Pan/tilt angles, aim mode, track logic (AUTO/MANUAL), status (ENGAGED/SAFE/SCANNING).         |
| **Right panel — `ENGAGEMENT PANEL`**   | Top 5 visible targets sorted by ID with distance-to-center.                                   |
| **`TARGET LOST — TAB to reacquire`**   | Manual mode only: your selected track left the frame. Press TAB to lock onto someone else.    |

---

## 🛡️ Safe Zones

Defined in `src/config.py:SAFE_ZONES` as normalized rectangles (resolution-independent). Defaults reserve the leftmost and rightmost 15% of the frame:

```python
SAFE_ZONES = [
    (0.0, 0.0, 0.15, 1.0),  # Left edge ("Doorway")
    (0.85, 0.0, 1.0, 1.0),  # Right edge
]
```

A target whose bbox center falls inside any zone is rendered orange, labeled `[SAFE]`, and excluded from primary selection in both auto and manual modes.

---

## 💾 What Gets Saved

When a stable identity (`ID-NN` or a trusted name like `COMMANDER`) is seen with confidence > 0.6 for the first time in a session, the rendered frame is written to:

```
runs/pose/track_<unix_ts>/imageN.jpg
```

Transient `Trk-N` and `Scanning…` IDs are **not** snapshotted — this avoids the double-save that would otherwise happen when identity resolves mid-track.

The directory is created at startup; `N` is a monotonic counter. Profile metadata, the current portrait-backed ID card and the imported facility record are persisted at their configured JSON paths; the transient recognition gallery remains session-local.

---

## 📂 Project Structure

```
.
├── main.py                  # Entry point. Camera capture, main loop, HUD rendering, registration.
├── bytetrack.yaml           # ByteTrack hyperparameters for ID persistence.
├── face_landmarker.task     # MediaPipe model (gitignored — download manually).
├── yolo11n-pose.pt          # YOLOv11 pose model (gitignored — auto-downloads).
├── requirements.txt
├── runs/pose/track_<ts>/    # Per-session auto-snapshot directory (gitignored).
└── src/
    ├── config.py            # SAFE_ZONES, TURRET_LIMITS, AIM_MODES, PIXELS_PER_DEGREE.
    ├── target_manager.py    # Per-frame target list, primary selection, aim-point math.
    ├── face_gallery.py      # Stored face samples and the match decision.
    ├── identity_manager.py  # Async face recognition. Yolo-id → PID mapping. Trusted gallery.
    ├── local_database.py    # Replaceable file-backed facility database adapter.
    ├── turret_controller.py # Existing PID controller for visual track response.
    ├── visualization.py     # HUD, face scan, permission matrix and registration overlays.
    └── skeleton_constants.py# COCO keypoint indices and skeleton edge list.
```

---

## 🔧 Troubleshooting

> **Not a security product.** The blink check stops a printed photo, not a video replay. Do not protect anything real with it.

If installation fails or the app crashes on startup, see [ERROR.md](ERROR.md) — it covers `dlib` compilation, missing model files, and MediaPipe issues on macOS ARM64.

Common runtime issues:

- **`q` doesn't quit** — Window doesn't have keyboard focus. Click the OpenCV window first.
- **Registration always shows `KEEP FACE STEADY`** — Face too small in the bbox or poor lighting. Move closer (face ≥ ~120 px tall) and improve lighting.
- **Trusted face match is unstable** — Adjust `--trusted-tolerance` between `0.45` and `0.60`, improve lighting and re-register; subsequent scans append to the gallery and improve match stability.
- **Permission matrix is empty** — Press `c` after startup or verify that the configured employee source profile exists.
- **ID card is not imported** — Press `u` after a card exists, or check that the configured database path is writable.
- **HUD stuttering when locked** — CPU bound. MediaPipe Face Landmarker on 1080p is the dominant cost; lower the resolution in `main.py:35-36` if needed.
- **Wrong webcam** — App opens index 0. Edit `cv2.VideoCapture(0)` in `main.py` to use a different device.

---

## 📐 Technical Details

See [TECHNICAL_DETAILS.md](TECHNICAL_DETAILS.md) for the algorithm reference: PID math, coordinate systems, async identity pipeline, and the locking-on-yolo_id rationale.

---

## 🤝 Contributing

1. Fork the repository.
2. Create a feature branch (`git checkout -b feature/your-thing`).
3. Commit your changes.
4. Open a Pull Request.

---

*Verified on macOS (Apple Silicon, M-series) with Python 3.11.*
