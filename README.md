# Terrain Feature Matching & Camera Localization

An OpenGL + OpenCV program that answers one question: **"Where is the camera, judging only by what it sees?"**

A 3D terrain is built from a heightmap. You fly a camera over it. When you press **K**, the program takes the picture the camera sees, matches its features against a bank of saved snapshots with known 3D points, and computes the camera's position and direction (*visual localization*). Because this is a simulation, the true camera pose is known too, so every result is reported with its exact error.

```
┌───────────── window ─────────────┐
│  LEFT: global view │ RIGHT: camera│
│  (fixed, shows the │ view (what   │
│   camera, path,    │ the camera   │
│   markers)         │ sees)        │
└──────────────────────────────────┘
```

---

## Quick start

### macOS (tested: Apple Silicon, macOS 27.2, Retina display)

```bash
xcode-select --install                 # compilers + make (once)
brew install glfw opencv pkg-config    # libraries (once)

git clone https://github.com/YazanBas/2D-3D-Pose-Estimation.git
cd 2D-3D-Pose-Estimation
make run            # build and start with terrain/dataset 2
make run MAP=1      # ... with terrain/dataset 1
make selftest       # automatic accuracy test (no interaction needed)
```

When the window opens, press **K**: the console prints where the program thinks the camera is and how far off that is. Press **H** at any time for the controls.

### Linux (not tested here)

```bash
sudo apt install build-essential pkg-config rsync libglfw3-dev libopencv-dev libgl-dev libxi-dev
git clone https://github.com/YazanBas/2D-3D-Pose-Estimation.git
cd 2D-3D-Pose-Estimation
make run
```

### Windows (MSYS2 UCRT64, not tested here)

The Makefile expects OpenCV from MSYS2 (`pacman -S mingw-w64-ucrt-x86_64-opencv`). Run `make`. Then copy the dataset next to the program once:
`dataset/snaps1`, `dataset/snaps2`, `dataset/heightmap1.png` and `dataset/heightmap2.png` go to `bin/res/`, and `dataset/correspondences1.csv` and `dataset/correspondences2.csv` go to `bin/`. Then run `cd bin && ./main`.

### Other make targets

| Command | What it does |
|---|---|
| `make` | Build `bin/main` and copy resources + dataset into `bin/` |
| `make run [MAP=1]` | Build and start the viewer |
| `make selftest [MAP=1]` | Build and run the localization accuracy test |
| `make reset-data` | Restore `bin/` dataset files from `dataset/` (removes pairs you added by picking) |
| `make clean` | Delete compiled objects and the binary |

Run `./main --help` (inside `bin/`) for command-line options: `--map 1|2` and `--selftest`.

---

## Controls

| Key | Action |
|---|---|
| **Mouse** | Look around (while the cursor is captured) |
| **W A S D** | Move the camera |
| **Scroll** | Zoom (field of view 20–120°) · **F** resets to 100° |
| **Tab** | Capture / release the mouse cursor |
| **K** | **Localize**: estimate the camera pose from the right view |
| **T** | Toggle between the true pose and the last estimated pose |
| **B** | Show / hide ORB feature points (green) on the right view |
| **N** | Save the right view as a PNG in `bin/res/captures/` |
| **R** | Start / stop recording the camera path (white line in the left view) |
| **Shift + R** | Start / stop playback of frames saved with K or B while recording |
| **← / →** | Previous / next frame during playback |
| **P** | Picking mode: click the right view to add a 3D–2D pair (left-view clicks add markers) |
| **C** | Estimate the pose from your picked pairs (needs ≥ 4) |
| **X** | Print the camera position · **H** print the controls |
| **Esc** | Quit |

The window title shows the current state: map, FOV, mouse mode, recording/playback, picking, and the last localization error.

### Markers in the left (global) view

| Marker | Meaning |
|---|---|
| White triangle | The camera (tip = position, wide end = viewing direction) |
| Green triangle | A pose estimated by K or C |
| Blue triangle | A frame saved while recording |
| White line | Recorded camera path |
| Small coloured dots | The 3D points used by the last localization, or your picked points |

---

## A 2-minute demo

1. `make run`, then press **K** right away. The console shows the closest snapshot, how many 2D–3D pairs were used, the estimated and true position, and the error. The left view shows a green camera marker.
2. Press **T** a few times to flip between the true and the estimated view. If they barely change, the estimate is good.
3. Fly lower with the mouse and **W/A/S/D** (heights of about 150–300 units, like the snapshots). Press **K** again. Errors there are typically **under 2 units**.
4. Press **B** to see the ORB features the matcher works with.
5. Press **P**, click 4 or more points in the right view, then press **C**. The pose is computed from your clicks alone. With exact clicks it matches the true pose to 0.00 units.

---

## How it works

### 1. Terrain
`heightmapN.png` is sampled at 5,000 random (seeded, so identical every run) points, and a Delaunay triangulation (`cv::Subdiv2D`) turns them into a mesh. The height comes from the gray value and the colour from the height: blue is low, red is high.

### 2. The dataset (`dataset/`)
For each map there are **22 snapshots** (`snapsN/snap_i.png`, 600×900 px, the right view) and a CSV with **150 2D–3D pairs per snapshot** (rows `x,y,z,u,v`: a terrain point and the pixel where it appears; 22 × 150 = 3,300 rows, in snapshot order). The pairs were made by clicking on the terrain in picking mode.

### 3. Feature bank (at start-up)
For every snapshot the program computes the camera pose implied by its 150 pairs, renders that view, and checks that the stored PNG shows the same picture. Then it extracts ~2,500 **ORB** features per snapshot (after CLAHE contrast enhancement).

### 4. Localization (key K)
1. Detect ORB features in the current right view (same preprocessing).
2. Match them against every snapshot (Hamming distance, Lowe ratio 0.75). Fit a **RANSAC homography** and keep the snapshot with the most consistent matches. If fewer than 40 matches agree, the result is rejected as low-confidence and the camera is not moved.
3. Use the homography to map that snapshot's 150 saved 2D points into the current image.
4. Feed the saved 3D points and the mapped 2D points to **`solvePnPRansac`** (4 px threshold), then refine with Levenberg–Marquardt on the inliers. The camera intrinsics match the renderer: `f = 450 / tan(fov/2)`, principal point (300, 450).
5. Convert OpenCV's rotation and translation to an OpenGL camera position, front vector and up vector.

### 5. Rendering
Everything is drawn into a fixed **1200×900 offscreen canvas** (two 600×900 views, the resolution of the dataset), then scaled into the window. Captures, picking and the PnP camera model therefore use the same pixels on any screen, including Retina displays and resized windows.

---

## Accuracy (`make selftest`)

The self-test renders, for each snapshot, the exact pose it was taken from ("exact") and that pose moved 25 units and turned 4° ("moved"), plus the viewer's start pose. It runs the same localization as K and compares the result with the known pose. A case passes if the position error is under 10 units and the direction error under 2°. The camera flies about 150–300 units above the terrain.

| | Passed | Median position error | Max position error | Median direction error |
|---|---|---|---|---|
| Map 1 | **45 / 45** | 0.79 | 4.74 | 0.16° |
| Map 2 | **43 / 45** | 0.53 | 12.26 | 0.12° |
| Map 1, offsets doubled (50 units, 8°) | 45 / 45 | 0.79 | 7.10 | 0.15° |
| Map 2, offsets doubled | 41 / 45 (1 correctly rejected) | 0.65 | 20.19 | 0.19° |

The two map-2 cases that miss are the start pose (12.3 units off; it is 500 units high, far above every snapshot) and one moved pose (2.45° off).

---

## Folder layout

```
2D-3D-Pose-Estimation/
├── Makefile              build / run / selftest / reset-data / clean
├── src/main.cpp          the whole application
├── src/7.3.camera.vs/.fs shaders (loaded at run time from ../src/)
├── includes/learnopengl  Shader class used by main.cpp
├── include/              GLFW / glad / glm / stb headers (macOS + Linux)
├── dataset/              ORIGINAL data: heightmaps, snapshots, correspondences
└── bin/                  build output; `make` copies the dataset here
    ├── main
    ├── correspondences1.csv / correspondences2.csv   (picking appends here)
    └── res/  heightmap1.png heightmap2.png snaps1/ snaps2/ captures/
```

The program always switches to the folder that holds `bin/main`, so it can be started from anywhere.

---

## Known limitations

- **Localization works best near the snapshot viewpoints.** The homography step treats the visible terrain as roughly flat. Close to the snapshots (height ~150–300) errors are about 0.5–2 units; at the start pose (height 500) they are about 10–30 units.
- **Map 2's snapshot images 0–18 do not match their saved pairs.** They were overwritten by later screenshots (the old B key saved over `snap_0`, `snap_1`, …). The start-up check detects this and uses views rendered from the saved camera poses, so localization is correct. The files in `dataset/` are not modified. Map 1's snapshots are all consistent.
- **4.5% of map 2's saved pairs point at hidden terrain** (the old picking kept the first triangle hit, not the nearest). RANSAC rejects them, and the fixed picking no longer creates them.
- On macOS, lines are 1 pixel wide (Apple's OpenGL core profile does not support wider lines).
- Picking (P + click in the right view) appends pairs to `bin/correspondencesN.csv`. Use `make reset-data` to restore the original files.

## Troubleshooting

| Problem | Fix |
|---|---|
| macOS: *"libglfw.3.dylib" cannot be opened / library load disallowed* | `brew install glfw` (the Makefile then uses Homebrew's GLFW instead of the bundled copy) |
| `opencv2/opencv.hpp` not found | `brew install opencv pkg-config` (Linux: `libopencv-dev`) |
| `ERROR: missing res/...` | Run `make` in the folder that holds the Makefile; it copies the dataset into `bin/` |
| Mouse is stuck in the window | Press **Tab** to free the cursor, **Esc** to quit |
| "Low confidence" after K | The view is far from every snapshot. Fly lower or towards the middle of the terrain and press K again |

---

## Changes made to get it working

- **Portability:** removed hard-coded `C:\Users\...` include and shader paths, added the macOS forward-compatible OpenGL context, linked OpenCV on macOS and Linux, used Homebrew's GLFW on macOS, made the window fit the screen, and runs from any folder.
- **Retina / window size:** an offscreen 1200×900 canvas replaces drawing straight to the window (which drew into a quarter of the window on Retina and broke captures and clicks).
- **Correct pose maths:** the PnP intrinsics used a hard-coded 65° FOV while the renderer uses 100° (the dataset fits 100° with 0.00 px error). The refinement step now uses RANSAC inliers only.
- **Reliable captures:** the image used for K, B and N is read right after the right view is drawn, not from the previous frame's back buffer.
- **Matching:** the same contrast enhancement for snapshots and live view, no snapping to nearby keypoints (it added error), a 4 px RANSAC threshold, and a low-confidence rejection. All were chosen with the self-test.
- **Dataset protection:** B no longer overwrites `snap_0…snap_21`. Saving a view is now N, which writes to `res/captures/`.
- **Picking:** uses the nearest visible triangle and clicks map correctly at any window size.
- **Controls:** one action per key press (Tab, X, arrows no longer repeat every frame), R and Shift+R no longer clash, T works on the first press, no mouse-look while the cursor is free, picking works outside playback, zoom is limited to 20–120°.

---

## Appendix: original setup notes

### Installing `make` and C/C++ compilers

**Windows (make):** install [Chocolatey](https://chocolatey.org/install) and run `choco install make` (as administrator), or install [MSYS2](https://www.msys2.org/) and run `pacman -S make`.

**Windows (compilers):** follow https://code.visualstudio.com/docs/cpp/config-mingw and check with `gcc --version` and `g++ --version`.

**macOS:** `xcode-select --install`, optionally [Homebrew](https://brew.sh/) and `brew install glfw`.

**Linux:** `sudo apt update`, `sudo apt install build-essential g++`, `sudo apt install libgl-dev libglfw3-dev libxi-dev`.

### Using Visual Studio Code
1. Install [VS Code](https://code.visualstudio.com/download), the *C/C++ Extension Pack* and the *Makefile Tools* extension.
2. Set the Makefile path to `Makefile`, run *Makefile: Configure*, choose the `main()` launch target and press Play. This also lets you debug.

### Library sources
[GLFW](https://www.glfw.org/) · [GLAD](https://glad.dav1d.de/) · [stb](https://github.com/nothings/stb) · [glm](https://github.com/g-truc/glm/releases/tag/1.0.1) · [OpenCV](https://opencv.org/)

### Useful guides
Building OpenGL: [Windows](https://www.youtube.com/watch?v=hRInLNR9iRg) · [macOS](https://www.youtube.com/watch?v=7-dL6a5_B3I) · [Linux](https://www.youtube.com/watch?v=JxDLGHil-Cw) · Tutorials: [The Cherno](https://www.youtube.com/watch?v=W3gAzLwfIP0&list=PLlrATfBNZ98foTJPJ_Ev03o2oq3-GGOS2) · [Victor Gordan](https://www.youtube.com/watch?v=XpBGwZNyUh0&list=PLPaoO-vpZnumdcb4tZc4x5Q-v7CkrQ6M-)
