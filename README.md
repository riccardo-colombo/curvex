<p align="center">
  <img src="assets/curvex_logo_wide.png" alt="Curvex" width="520">
</p>

<p align="center"><b>Cavity · Convexity · Curvature maps from displacement — UDIM aware, live preview.</b></p>

---

Curvex is a small standalone tool that turns a displacement / height map into **cavity**, **convexity** and **curvature** masks, with a real-time preview and batch export of whole UDIM sets. The maps are meant to be used as **masks in texturing and lookdev**: to drive colour, roughness and breakup in Mari, Substance Painter, Houdini or your shader.

I built it because extracting cavity maps was a small but recurring step in my creature texturing workflow, and I wanted a dedicated, fast tool for it.

> **Made with AI.** Curvex was developed together with [Claude](https://claude.ai), Anthropic's AI assistant. I defined what the tool should do, the workflow, the interface and the logo, and tested it on my own assets; the code was written with Claude.

![Curvex screenshot](assets/screenshot.png)

![Displacement, cavity, convexity and curvature](assets/comparison.jpg)
<sub>Dragon skin displacement (4K UDIM) and the three maps Curvex extracts from it, default settings + Auto intensity.</sub>

## What the maps are for

| Map | White where… | Typical uses |
|---|---|---|
| **Cavity** | the surface goes in: pores, wrinkles, cracks, gaps between scales | darker or more saturated colour in the crevices, dirt and grime, ambient-occlusion-like darkening, rougher or wetter recesses |
| **Convexity** | the surface comes out: ridges, scale tips, raised edges | lighter or faded colour on the tips, edge wear and dry skin, sun bleaching, sheen and specular breakup |
| **Curvature** | both in one map, around mid-grey | a single mask to split with levels in Mari / Painter, or to drive a ramp in the shader |
| **Packed RGB** | one map per channel, e.g. R = cavity, G = convexity, B = curvature | one file instead of three: read the channel you need in Mari, Painter, Houdini or the shader |

For creatures in particular, the masks follow the sculpted detail exactly, so colour variation lands where the displacement actually is: between the scales, along the wrinkles, on the ridges.

## Features

- **Displacement in, masks out**: EXR (16/32-bit float), TIFF and PNG (8/16-bit).
- **UDIM aware**: open one tile and the whole sequence is loaded. View every tile in its UV layout, or double-click a tile to inspect it on its own.
- **Live preview** while dragging the sliders. In *Full* mode the single-tile view refines to full resolution when you stop.
- **Pixel readout**: hover the image to read the source value (the height stored in the displacement), its distance from the midpoint and the map value, handy when setting up the displacement in ZBrush or your renderer. As in Nuke, `Ctrl`+click pins a pixel, `Ctrl`+`Shift`+drag measures an area (average, min and max source value), `Ctrl`+right-click clears. Values marked `≈` come from the preview.
- **Two scales** (fine detail and broad forms), each with its own radius and weight.
- **Levels**: intensity with *Auto* level, threshold, gamma, invert options.
- **Packed RGB export**: put cavity, convexity and curvature in the R, G and B channels of a single file. Each channel is assignable (or left black) and can keep **all its own settings** (radius, weight, intensity, threshold, gamma): tune a map, press *Set* on R, G or B, and *Edit* loads them back into the sliders.
- **Viewport toolbar**: switch grid / single tile and channel right above the image; when viewing Packed RGB, isolate R, G or B from the panel in the corner.
- **Batch export**: all tiles or just the current one, in PNG 16/8-bit (default, light), TIFF 16-bit or EXR 32/16-bit, at the original resolution or downsized (e.g. 8K input → 4K, 2K, 1K masks). Files are named `Name_map.1001` (e.g. `Dragon_cavity.1001.exr`), with an optional version (`Dragon_cavity_v002.1001.exr`); a summary shows how many files will be written.
- Works with displacements centred on 0 or 0.5: the result is the same.

## Installation

### Option A — download the app (recommended)

No Python needed. Go to the [Releases](../../releases) page and pick the file for you:

| File | For |
|---|---|
| `Curvex-Setup-x.y.z.exe` | **Windows, installer** — recommended |
| `Curvex-windows.zip` | **Windows, portable** — no installation, runs from any folder or USB drive |
| `Curvex-linux.tar.gz` | **Linux** |

**Windows — installer**

1. Download `Curvex-Setup-x.y.z.exe` and run it.
2. Follow the wizard: choose the install folder and, if you like, a desktop shortcut. No admin rights needed.
3. Launch Curvex from the Start menu. To remove it: *Settings → Apps → Curvex → Uninstall*.

> **Windows SmartScreen.** The app is not code-signed, so the first time Windows may show *"Windows protected your PC"*. Click **More info → Run anyway**.

**Windows — portable** (no install)

Handy on studio or work machines where you are not allowed to install software, or to carry Curvex on a USB drive.

1. Download `Curvex-windows.zip` and extract it anywhere.
2. Run `Curvex\Curvex.exe`. Keep the executable next to its `_internal` folder.
3. To remove it, just delete the folder.

**Linux**

Download `Curvex-linux.tar.gz`, extract it and run `./Curvex/Curvex` from a terminal.

> **Missing Qt library.** On some distributions (e.g. Ubuntu 22.04+) Qt needs one extra system package. If the app does not start, run `sudo apt install libxcb-cursor0` and try again.

### Option B — run from source

Requires **Python 3.10 or newer**. On Windows, tick *"Add python.exe to PATH"* when installing Python from [python.org](https://www.python.org/downloads/).

1. Download this repository: green **Code** button → **Download ZIP**, then extract it (or `git clone` it).
2. Start Curvex:
   - **Windows**: double-click `Run_Curvex.bat`.
   - **Linux / macOS**: in a terminal, run `./run_curvex.sh`.

The first launch creates a local Python environment (`.venv`) and installs the dependencies, which takes a few minutes. After that Curvex opens immediately. macOS should work from source but has not been tested.

**Build your own executable (optional)**: run `Build_exe.bat` on Windows or `./build_linux.sh` on Linux after the first launch. The result is in `dist/Curvex/`. Ignore the `build/` folder: it only holds temporary files.

**Build the Windows installer (optional)**: install [Inno Setup 6](https://jrsoftware.org/isdl.php), run `Build_exe.bat`, then `Build_installer.bat`. The installer is written to `dist/Curvex-Setup-x.y.z.exe`. Releases on GitHub build it automatically.

## Usage

1. Drag a displacement file, several files or a folder onto the window (or use *Open files…* / *Open folder…*).
2. Pick the channel to preview: Cavity, Convexity, Curvature or Source.
3. Tune the radii and weights, press **Auto** for a starting intensity, then refine with Threshold and Gamma.
4. Choose the maps (separate and/or packed RGB), format, output folder, base name, optional version and which tiles, then **Export**.

Viewer: mouse wheel to zoom, drag to pan, `F` to fit. Double-click a UDIM to open it; in single-tile view, `A` / `D` (or ← / →) step through the tiles and a double-click (or `Esc`) goes back to the grid. A hint bar at the bottom of the viewport shows the shortcuts.

## How it works

Curvature is computed as a multi-scale difference of Gaussians on the height:

```
detail = Σ weight_i · (height − gaussian(height, radius_i))
```

Negative detail is cavity, positive detail is convexity; the curvature map combines both around mid-grey. Radii are expressed in pixels at full resolution, so the preview matches the export. Each UDIM tile is processed independently with reflected borders, because neighbouring UDIMs are not contiguous on the mesh.

## Built with

Developed with [Claude](https://claude.ai) (Anthropic).  
[PySide6](https://doc.qt.io/qtforpython/) · [OpenImageIO](https://github.com/AcademySoftwareFoundation/OpenImageIO) · [OpenCV](https://opencv.org/) · [NumPy](https://numpy.org/)
Fonts: [Bebas Neue](https://fonts.google.com/specimen/Bebas+Neue) and [Karla](https://fonts.google.com/specimen/Karla), SIL Open Font License (see `fonts/`).

## License

MIT © Riccardo Colombo — [riccardocolombo.xyz](https://www.riccardocolombo.xyz/)
