#!/usr/bin/env python3
"""
Curvex - cavity / convexity / curvature maps from displacement maps.

- Reads EXR (16/32-bit float), TIFF / PNG (8/16-bit)
- UDIM aware: load one tile or a whole folder, preview as a UV grid or single tile
- Live preview while dragging the sliders
- Batch export of all tiles

Curvature is computed as a multi-scale difference of Gaussians on the height:
    detail = sum_i  weight_i * (height - gaussian(height, radius_i))
Negative detail = cavity, positive detail = convexity.
Each UDIM tile is processed on its own (neighbouring UDIMs are not contiguous
on the mesh), image borders use reflect padding.
"""
import os
import re
import sys
import math
import time
import threading
import json
import traceback
from dataclasses import dataclass, asdict, fields

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import numpy as np
import cv2

try:  # optional, more robust EXR/TIFF reader if installed
    import OpenImageIO as oiio  # type: ignore
except Exception:  # pragma: no cover
    oiio = None

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

APP_NAME = "Curvex"
IMAGE_EXTS = {".exr", ".tif", ".tiff", ".png"}
UDIM_RE = re.compile(r"(?<!\d)(1\d{3})(?!\d)")
GRID_SIZE = 512     # tile size in the grid preview
MID_SIZE = 2048     # cached single-tile preview size
MAP_NAMES = ("cavity", "convexity", "curvature")

EXPORT_FORMATS = {
    "EXR 32-bit float": ("exr", "f32"),
    "EXR 16-bit half": ("exr", "f16"),
    "TIFF 16-bit": ("tif", "u16"),
    "PNG 16-bit": ("png", "u16"),
    "PNG 8-bit": ("png", "u8"),
}


# --------------------------------------------------------------------------- IO
def read_height(path):
    """Read an image as a single-channel float32 array (first/red channel)."""
    out = None
    if oiio is not None:
        try:
            cfg = oiio.ImageSpec()
            cfg.attribute("oiio:UnassociatedAlpha", 1)  # never multiply the height by the alpha
            buf = oiio.ImageBuf(path, 0, 0, cfg)
            if not buf.has_error:
                px = buf.get_pixels(oiio.FLOAT)
                if px is not None and np.size(px):
                    px = np.asarray(px, dtype=np.float32)
                    out = px[..., 0] if px.ndim == 3 else px
        except Exception:
            out = None
    if out is None:
        data = np.fromfile(path, dtype=np.uint8)  # unicode-safe on Windows
        img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise IOError(f"Cannot read {os.path.basename(path)}")
        if img.ndim == 3:
            img = img[..., 2] if img.shape[2] >= 3 else img[..., 0]  # BGR -> R
        if img.dtype == np.uint8:
            out = img.astype(np.float32) / 255.0
        elif img.dtype == np.uint16:
            out = img.astype(np.float32) / 65535.0
        else:
            out = img.astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(out, dtype=np.float32)


def write_map(path, arr, kind):
    if oiio is not None:
        ext = os.path.splitext(path)[1].lower()
        if kind == "u16":
            data, fmt = (np.clip(arr, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16), oiio.UINT16
        elif kind == "u8":
            data, fmt = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), oiio.UINT8
        elif kind == "f16":
            data, fmt = np.ascontiguousarray(arr, dtype=np.float32), oiio.HALF
        else:
            data, fmt = np.ascontiguousarray(arr, dtype=np.float32), oiio.FLOAT
        if data.ndim == 2:
            data = data[..., None]
        h, w, nc = data.shape
        spec = oiio.ImageSpec(w, h, nc, fmt)
        spec.channelnames = ("Y",) if nc == 1 else ("R", "G", "B")
        if ext == ".exr":
            spec.attribute("compression", "zip")
        elif ext in (".tif", ".tiff"):
            spec.attribute("compression", "lzw")
        out = oiio.ImageOutput.create(path)
        if out is None or not out.open(path, spec):
            raise IOError(f"Cannot write {os.path.basename(path)}: {oiio.geterror()}")
        ok = out.write_image(np.ascontiguousarray(data))  # OIIO wants (h, w, c)
        out.close()
        if not ok:
            raise IOError(f"Cannot write {os.path.basename(path)}: {oiio.geterror()}")
        return
    ext = os.path.splitext(path)[1].lower()
    params = []
    if ext == ".exr":
        img = np.ascontiguousarray(arr, dtype=np.float32)
        params = [cv2.IMWRITE_EXR_TYPE,
                  cv2.IMWRITE_EXR_TYPE_HALF if kind == "f16" else cv2.IMWRITE_EXR_TYPE_FLOAT]
        comp = getattr(cv2, "IMWRITE_EXR_COMPRESSION", None)
        zipc = getattr(cv2, "IMWRITE_EXR_COMPRESSION_ZIP", None)
        if comp is not None and zipc is not None:
            params += [comp, zipc]
    elif kind == "u16":
        img = (np.clip(arr, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)
    else:
        img = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if img.ndim == 3:
        img = np.ascontiguousarray(img[..., ::-1])  # RGB -> BGR for OpenCV
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise IOError(f"Cannot encode {os.path.basename(path)}")
    buf.tofile(path)


def downsize(a, size):
    h, w = a.shape[:2]
    m = max(h, w)
    if m <= size:
        return a
    f = size / m
    return cv2.resize(a, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)


# ------------------------------------------------------------------ UDIM sets
def split_udim(path):
    stem, ext = os.path.splitext(os.path.basename(path))
    ms = list(UDIM_RE.finditer(stem))
    if not ms:
        return None, stem, ext.lower()
    m = ms[-1]
    return int(m.group(1)), stem[:m.start()] + "<UDIM>" + stem[m.end():], ext.lower()


def clean_name(s):
    s = re.sub(r"([._\- ])[._\- ]+", r"\1", s)
    return s.strip("._- ")


def gather_set(paths):
    """Return (set_name, [(udim|None, name, path)]) from dropped/selected files or folders."""
    files = []
    for p in paths:
        if os.path.isdir(p):
            for f in sorted(os.listdir(p)):
                if os.path.splitext(f)[1].lower() in IMAGE_EXTS:
                    files.append(os.path.join(p, f))
        elif os.path.splitext(p)[1].lower() in IMAGE_EXTS:
            files.append(p)
    if not files:
        return None, []

    # a single UDIM file -> pick up its siblings
    if len(files) == 1:
        udim, key, ext = split_udim(files[0])
        if udim is not None:
            d = os.path.dirname(files[0])
            files = [os.path.join(d, f) for f in sorted(os.listdir(d))
                     if split_udim(f)[1:] == (key, ext) and split_udim(f)[0] is not None]

    groups = {}
    singles = []
    for f in files:
        udim, key, ext = split_udim(f)
        if udim is None:
            singles.append(f)
        else:
            groups.setdefault((os.path.dirname(f), key, ext), {})[udim] = f

    if groups:
        def score(k):
            name = k[1].lower()
            pref = any(w in name for w in ("disp", "height", "bump"))
            exported = re.search(r"_(cavity|convexity|curvature|packed)(?=[._]|$)", name) is not None
            return (not exported, len(groups[k]), pref)
        best = max(groups, key=score)
        name = clean_name(best[1].replace("<UDIM>", ""))
        entries = [(u, name, groups[best][u]) for u in sorted(groups[best])]
        return name, entries

    entries = [(None, os.path.splitext(os.path.basename(f))[0], f) for f in singles]
    return entries[0][1] if len(entries) == 1 else os.path.basename(os.path.dirname(singles[0])), entries


@dataclass
class Tile:
    udim: object
    name: str
    path: str
    pos: tuple
    w: int
    h: int
    grid: np.ndarray
    mid: np.ndarray
    vmin: float = 0.0
    vmax: float = 1.0

    @property
    def label(self):
        return str(self.udim) if self.udim is not None else self.name


# ---------------------------------------------------------------- processing
@dataclass
class Settings:
    fine_radius: float = 2.0
    fine_weight: float = 1.0
    broad_radius: float = 16.0
    broad_weight: float = 0.5
    invert_height: bool = False
    intensity: float = 1.0
    threshold: float = 0.0
    gamma: float = 1.0
    invert_cavity: bool = False
    invert_convexity: bool = False


def gaussian(h, sigma):
    if sigma < 0.3:
        return h
    if sigma > 12.0:  # wide blur: do it on a smaller image (much faster, same look)
        f = int(sigma / 4.0)
        H, W = h.shape
        sw, sh = max(2, W // f), max(2, H // f)
        small = cv2.resize(h, (sw, sh), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigma * sw / W, borderType=cv2.BORDER_REFLECT)
        return cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(h, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def raw_detail(h, s, scale):
    """Height minus its blurred versions. Radii are in full-resolution pixels."""
    d = np.zeros_like(h)
    for r, w in ((s.fine_radius, s.fine_weight), (s.broad_radius, s.broad_weight)):
        if w > 0:
            d += w * (h - gaussian(h, r * scale))
    return -d if s.invert_height else d


def _shape(v, s):
    if s.threshold > 0:
        v = (v - s.threshold) / (1.0 - s.threshold)
    v = np.clip(v, 0.0, 1.0)
    if abs(s.gamma - 1.0) > 1e-6:
        v = np.power(v, s.gamma)
    return v


def maps_from_detail(d, s, which):
    out = {}
    cav = conv = None
    if "cavity" in which or "curvature" in which:
        cav = _shape(-d, s)
    if "convexity" in which or "curvature" in which:
        conv = _shape(d, s)
    if "cavity" in which:
        out["cavity"] = 1.0 - cav if s.invert_cavity else cav
    if "convexity" in which:
        out["convexity"] = 1.0 - conv if s.invert_convexity else conv
    if "curvature" in which:
        out["curvature"] = 0.5 + 0.5 * (conv - cav)
    return out


PACK_CHOICES = ("cavity", "convexity", "curvature", "black")


def packed_from_height(h, live, scale, lo, hi, pack, slots=(None, None, None)):
    """RGB array where each channel uses its own saved settings (or the live ones)."""
    R = max(hi - lo, 1e-8)
    cache, chans = {}, []
    for name, slot in zip(pack, slots):
        if name not in MAP_NAMES:
            chans.append(np.zeros(h.shape, np.float32))
            continue
        st = slot or live
        key = tuple(sorted(asdict(st).items()))
        if key not in cache:
            cache[key] = raw_detail(h, st, scale) * (st.intensity / R)
        chans.append(maps_from_detail(cache[key], st, (name,))[name])
    return np.dstack(chans).astype(np.float32)


def compute_channel(h, s, scale, lo, hi, channel, pack=("cavity", "convexity", "curvature"), slots=(None, None, None)):
    R = max(hi - lo, 1e-8)
    if channel == "source":
        return (h - lo) / R
    if channel == "packed rgb":
        return packed_from_height(h, s, scale, lo, hi, pack, slots)
    d = raw_detail(h, s, scale) * (s.intensity / R)
    return maps_from_detail(d, s, (channel,))[channel]


def settings_summary(st):
    txt = f"r {st.fine_radius:.3g}/{st.broad_radius:.3g}  ×{st.intensity:.3g}"
    if st.threshold > 0:
        txt += f"  thr {st.threshold:.2g}"
    if abs(st.gamma - 1) > 1e-3:
        txt += f"  γ {st.gamma:.2g}"
    return txt


def auto_intensity(h, s, lo, hi):
    """Intensity so that the strongest 1% of the *detailed* pixels reaches 1.0.

    Flat areas (empty space outside the UV islands, constant padding) are ignored,
    otherwise a mostly empty tile would push the intensity to the maximum.
    Returns (intensity, fraction_of_pixels_used)."""
    R = max(hi - lo, 1e-8)
    step = 4 if max(h.shape) > 4096 else 2
    d = np.abs(raw_detail(h, s, 1.0)[::step, ::step])
    peak = float(d.max())
    if peak <= R * 1e-4:  # flat / empty tile: nothing to measure, keep the current value
        return s.intensity, 0.0
    active = d[d > max(peak * 1e-3, R * 1e-5)]
    frac = active.size / d.size
    if active.size < 100:
        return s.intensity, frac
    p = float(np.percentile(active, 99.0))
    if p <= 1e-12:
        return s.intensity, frac
    return float(min(max(R / p, 0.01), 1e6)), frac


def to_u8(a):
    return np.ascontiguousarray((np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))


def build_output_name(template, name, map_name, udim, ext):
    s = template.replace("{name}", name).replace("{map}", map_name)
    s = s.replace("{udim}", str(udim) if udim is not None else "")
    return clean_name(s) + "." + ext


# ------------------------------------------------------------------- workers
class WorkerSignals(QtCore.QObject):
    done = QtCore.Signal(object)
    error = QtCore.Signal(str)
    progress = QtCore.Signal(int, int, str)


class Worker(QtCore.QRunnable):
    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self.signals = WorkerSignals()
        self.setAutoDelete(False)

    def run(self):
        try:
            try:
                res = self.fn(*self.args, progress=self.signals.progress.emit, **self.kwargs)
            except Exception as e:
                self.signals.error.emit(f"{e}\n\n{traceback.format_exc()}")
            else:
                self.signals.done.emit(res)
        except RuntimeError:
            pass  # the window was closed while this job was running


def load_tiles(entries, progress):
    tiles, los, his = [], [], []
    first_full, first_path, first_flat = None, None, True
    n = len(entries)
    for i, (udim, name, path) in enumerate(entries):
        progress(i, n, f"Loading {os.path.basename(path)}")
        full = read_height(path)
        h, w = full.shape
        sub = full[::4, ::4] if max(h, w) >= 2048 else full
        lo, hi = np.percentile(sub, [0.5, 99.5])
        los.append(float(lo))
        his.append(float(hi))
        if udim is not None:
            pos = ((udim - 1001) % 10, (udim - 1001) // 10)
        else:
            pos = (i % 10, i // 10)
        vmin, vmax = float(full.min()), float(full.max())
        tiles.append(Tile(udim, name, path, pos, w, h, downsize(full, GRID_SIZE), downsize(full, MID_SIZE), vmin, vmax))
        # Auto level needs a tile with some detail: skip flat ones
        if first_full is None or (first_flat and vmax - vmin > 1e-6):
            first_full, first_path, first_flat = full, path, vmax - vmin <= 1e-6
    progress(n, n, "")
    return tiles, min(los), max(his), first_full, first_path


def guess_midpoint(tiles):
    """0.5 or 0, whichever is closer to the typical height of the set."""
    med = float(np.median([np.median(t.grid) for t in tiles]))
    return 0.5 if abs(med - 0.5) < abs(med) else 0.0


# ---------------------------------------------------------------- widgets
class ParamSlider(QtWidgets.QWidget):
    valueChanged = QtCore.Signal(float)
    STEPS = 1000

    def __init__(self, label, lo, hi, value, decimals=2, log=False, tooltip=""):
        super().__init__()
        self.lo, self.hi, self.log = lo, hi, log
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.label = QtWidgets.QLabel(label)
        self.label.setMinimumWidth(96)
        self.label.setObjectName("ParamLabel")
        self.slider = QtWidgets.QSlider(Qt.Horizontal)
        self.slider.setRange(0, self.STEPS)
        self.spin = QtWidgets.QDoubleSpinBox()
        self.spin.setDecimals(decimals)
        self.spin.setRange(lo, hi)
        self.spin.setSingleStep(10 ** -decimals * 10 if decimals else 1)
        self.spin.setKeyboardTracking(False)
        self.spin.setMinimumWidth(78)
        self.spin.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)
        self.spin.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        for wdg in (self.label, self.slider, self.spin):
            wdg.setToolTip(tooltip)
        lay.addWidget(self.label)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.spin)
        self.slider.valueChanged.connect(self._from_slider)
        self.spin.valueChanged.connect(self._from_spin)
        self.setValue(value, emit=False)

    def _t(self, v):
        v = min(max(v, self.lo), self.hi)
        if self.log:
            return (math.log(v) - math.log(self.lo)) / (math.log(self.hi) - math.log(self.lo))
        return (v - self.lo) / (self.hi - self.lo)

    def _v(self, t):
        if self.log:
            return math.exp(math.log(self.lo) + t * (math.log(self.hi) - math.log(self.lo)))
        return self.lo + t * (self.hi - self.lo)

    def _from_slider(self, i):
        v = self._v(i / self.STEPS)
        self.spin.blockSignals(True)
        self.spin.setValue(v)
        self.spin.blockSignals(False)
        self.valueChanged.emit(self.spin.value())

    def _from_spin(self, v):
        self.slider.blockSignals(True)
        self.slider.setValue(round(self._t(v) * self.STEPS))
        self.slider.blockSignals(False)
        self.valueChanged.emit(v)

    def value(self):
        return self.spin.value()

    def setValue(self, v, emit=True):
        self.spin.blockSignals(True)
        self.slider.blockSignals(True)
        self.spin.setValue(v)
        self.slider.setValue(round(self._t(self.spin.value()) * self.STEPS))
        self.spin.blockSignals(False)
        self.slider.blockSignals(False)
        if emit:
            self.valueChanged.emit(self.spin.value())


class VersionSpin(QtWidgets.QSpinBox):
    """v001, v002, ..."""
    def __init__(self):
        super().__init__()
        self.setRange(1, 999)
        self.setButtonSymbols(QtWidgets.QAbstractSpinBox.UpDownArrows)
        self.setMinimumWidth(90)

    def textFromValue(self, v):
        return f"v{v:03d}"

    def valueFromText(self, text):
        digits = "".join(ch for ch in text if ch.isdigit())
        return int(digits) if digits else 1

    def validate(self, text, pos):
        return (QtGui.QValidator.Acceptable, text, pos)


class ImageView(QtWidgets.QWidget):
    tileActivated = QtCore.Signal(int)
    backToGrid = QtCore.Signal()
    hovered = QtCore.Signal(object)   # (rect index or -1, u, v) in 0..1, or None
    sampled = QtCore.Signal(object)   # (rect index or -1, u0, v0, u1, v1), a point if u0 == u1; None clears

    def __init__(self):
        super().__init__()
        self.img = None
        self.zoom = 1.0
        self.off = QtCore.QPointF(0, 0)
        self.rects = []
        self.labels = []
        self._drag = None
        self._mouse = None
        self._area = None    # (rect index, u, v) where a Ctrl+Shift drag started
        self.marker = None   # pinned sample to draw: (rect index, u0, v0, u1, v1)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(400, 300)
        self.hint = "Drop a displacement map (or a folder of UDIMs) here, or use Open…"
        self.overlay = None
        self.shortcuts = []   # [(keys, action)] drawn as a hint bar at the bottom
        self._fit_zoom = None
        self._auto_fit = True  # stay fitted to the viewport until the user zooms or pans

    def place_overlay(self):
        if self.overlay is not None:
            self.overlay.adjustSize()
            self.overlay.move(self.width() - self.overlay.width() - 14, 14)
            self.overlay.raise_()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.img is not None:
            if self._auto_fit:
                self.fit()
            else:  # keep what was in the centre of the view in the centre
                d = QtCore.QPointF(e.size().width() - e.oldSize().width(), e.size().height() - e.oldSize().height())
                if e.oldSize().width() > 0:
                    self.off += d / 2
        self.place_overlay()

    def set_image(self, qimg, rects=None, labels=None, refit=False):
        old = self.img
        self.img = qimg
        self.rects = rects or []
        self.labels = labels or []
        if refit or old is None:
            self.fit()
        elif old.width() != qimg.width():
            f = old.width() / qimg.width()
            self.zoom *= f
            if self._fit_zoom:
                self._fit_zoom *= f
        self.update()

    def hit(self, pos):
        """What is under a widget position: (rect index, u, v), index -1 for a single tile, None outside."""
        if self.img is None or pos is None:
            return None
        x = (pos.x() - self.off.x()) / self.zoom
        y = (pos.y() - self.off.y()) / self.zoom
        rects = self.rects or [(0, 0, self.img.width(), self.img.height())]
        for i, (rx, ry, rw, rh) in enumerate(rects):
            if rx <= x < rx + rw and ry <= y < ry + rh:
                return (i if self.rects else -1), (x - rx) / rw, (y - ry) / rh
        return None

    def _area_to(self, pos):
        """Sample from the start of the drag to pos, clamped to the tile where it started."""
        i, u0, v0 = self._area
        rx, ry, rw, rh = self.rects[i] if i >= 0 else (0, 0, self.img.width(), self.img.height())
        u = min(max(((pos.x() - self.off.x()) / self.zoom - rx) / rw, 0.0), 1.0)
        v = min(max(((pos.y() - self.off.y()) / self.zoom - ry) / rh, 0.0), 1.0)
        return i, min(u0, u), min(v0, v), max(u0, u), max(v0, v)

    def _paint_marker(self, p):
        if self.marker is None:
            return
        i, u0, v0, u1, v1 = self.marker
        if i >= len(self.rects):
            return
        rx, ry, rw, rh = self.rects[i] if i >= 0 else (0, 0, self.img.width(), self.img.height())
        a = QtCore.QPointF(self.off.x() + (rx + u0 * rw) * self.zoom, self.off.y() + (ry + v0 * rh) * self.zoom)
        b = QtCore.QPointF(self.off.x() + (rx + u1 * rw) * self.zoom, self.off.y() + (ry + v1 * rh) * self.zoom)
        p.setBrush(Qt.NoBrush)
        for col, wd in ((QtGui.QColor(0, 0, 0, 200), 3), (QtGui.QColor(THEME["accent"]), 1.5)):
            p.setPen(QtGui.QPen(col, wd))
            if (u0, v0) == (u1, v1):
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    d = QtCore.QPointF(dx, dy)
                    p.drawLine(a + d * 4, a + d * 12)
            else:
                p.drawRect(QtCore.QRectF(a, b))

    def emit_hover(self):
        h = self.hit(self._mouse)
        self.setCursor(Qt.CrossCursor if h else Qt.ArrowCursor)
        self.hovered.emit(h)

    def leaveEvent(self, e):
        self._mouse = None
        self.emit_hover()

    def fit(self):
        if self.img is None:
            return
        m = 16
        z = min((self.width() - 2 * m) / self.img.width(), (self.height() - 2 * m) / self.img.height())
        self.zoom = max(z, 1e-3)
        self._fit_zoom = self.zoom
        self._auto_fit = True
        self.off = QtCore.QPointF((self.width() - self.img.width() * self.zoom) / 2,
                                  (self.height() - self.img.height() * self.zoom) / 2)
        self.update()

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor(THEME['view']))
        if self.img is None:
            f = QtGui.QFont(FONTS["title"], 34)
            p.setFont(f)
            p.setPen(QtGui.QColor(THEME["border_hi"]))
            r = self.rect().adjusted(0, -40, 0, -40)
            p.drawText(r, Qt.AlignCenter, "DROP A DISPLACEMENT")
            f = QtGui.QFont(FONTS["body"], 10)
            f.setLetterSpacing(QtGui.QFont.AbsoluteSpacing, 2.0)
            p.setFont(f)
            p.setPen(QtGui.QColor(THEME["muted"]))
            p.drawText(self.rect().adjusted(0, 30, 0, 30), Qt.AlignCenter,
                       "FILE · UDIM SEQUENCE · FOLDER")
            return
        target = QtCore.QRectF(self.off.x(), self.off.y(),
                               self.img.width() * self.zoom, self.img.height() * self.zoom)
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, self.zoom < 1.0)
        p.drawImage(target, self.img)
        self._paint_marker(p)
        self._paint_shortcuts(p)
        if self.labels:
            f = QtGui.QFont(FONTS["body"], 10)
            f.setWeight(QtGui.QFont.Bold)
            f.setLetterSpacing(QtGui.QFont.AbsoluteSpacing, 1.5)
            p.setFont(f)
            for (x, y, w, h), text in zip(self.rects, self.labels):
                pt = QtCore.QPointF(self.off.x() + x * self.zoom + 10, self.off.y() + y * self.zoom + 22)
                p.setPen(QtGui.QColor(0, 0, 0, 200))
                p.drawText(pt + QtCore.QPointF(1, 1), text)
                p.setPen(QtGui.QColor(THEME['accent']))
                p.drawText(pt, text)

    def _paint_shortcuts(self, p):
        if not self.shortcuts:
            return
        p.save()
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        fk = QtGui.QFont(FONTS["body"], 9)
        fk.setWeight(QtGui.QFont.Bold)
        ft = QtGui.QFont(FONTS["body"], 9)
        mk, mt = QtGui.QFontMetrics(fk), QtGui.QFontMetrics(ft)
        items = []
        for keys, action in self.shortcuts:
            kw = [mk.horizontalAdvance(k) + 12 for k in keys]
            items.append((keys, kw, action, sum(kw) + 4 * (len(keys) - 1) + 6 + mt.horizontalAdvance(action)))
        gap = 22
        total = sum(i[3] for i in items) + gap * (len(items) - 1) + 28
        h = 30
        x = (self.width() - total) / 2
        y = self.height() - h - 12
        p.setPen(QtGui.QPen(QtGui.QColor(THEME["border_hi"]), 1))
        p.setBrush(QtGui.QColor(21, 21, 19, 215))
        p.drawRoundedRect(QtCore.QRectF(x, y, total, h), 15, 15)
        x += 14
        for keys, kw, action, iw in items:
            for k, w_ in zip(keys, kw):
                r = QtCore.QRectF(x, y + 6, w_, h - 12)
                p.setPen(QtGui.QPen(QtGui.QColor(THEME["border_hi"]), 1))
                p.setBrush(QtGui.QColor(THEME["field"]))
                p.drawRoundedRect(r, 4, 4)
                p.setFont(fk)
                p.setPen(QtGui.QColor(THEME["text"]))
                p.drawText(r, Qt.AlignCenter, k)
                x += w_ + 4
            x += 2
            p.setFont(ft)
            p.setPen(QtGui.QColor(THEME["muted"]))
            aw = mt.horizontalAdvance(action)
            p.drawText(QtCore.QRectF(x, y, aw + 2, h), Qt.AlignVCenter | Qt.AlignLeft, action)
            x += aw + gap
        p.restore()

    def wheelEvent(self, e):
        if self.img is None:
            return
        f = 1.0015 ** e.angleDelta().y()
        self._auto_fit = False
        pos = e.position()
        self.off = pos - (pos - self.off) * f
        self.zoom *= f
        self._mouse = pos
        self.emit_hover()
        self.update()

    def mousePressEvent(self, e):
        ctrl, shift = e.modifiers() & Qt.ControlModifier, e.modifiers() & Qt.ShiftModifier
        if ctrl and e.button() == Qt.RightButton:
            self.sampled.emit(None)
        elif ctrl and e.button() == Qt.LeftButton:
            h = self.hit(e.position())
            if h and shift:
                self._area = h
            elif h:
                self.sampled.emit(h + h[1:])
        elif e.button() in (Qt.LeftButton, Qt.MiddleButton):
            self._drag = e.position()

    def mouseMoveEvent(self, e):
        if self._area is not None:
            self.sampled.emit(self._area_to(e.position()))
            return
        if self._drag is not None:
            self._auto_fit = False
            self.off += e.position() - self._drag
            self._drag = e.position()
            self.update()
        self._mouse = e.position()
        self.emit_hover()

    def mouseReleaseEvent(self, e):
        self._drag = None
        self._area = None

    def mouseDoubleClickEvent(self, e):
        if e.modifiers() & Qt.ControlModifier:
            self.mousePressEvent(e)  # quick Ctrl+clicks are samples, not a double-click
            return
        if not self.rects:
            if self.img is not None and self._fit_zoom and abs(self.zoom / self._fit_zoom - 1.0) < 0.02:
                self.backToGrid.emit()
            else:
                self.fit()
            return
        h = self.hit(e.position())
        if h:
            self.tileActivated.emit(h[0])

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_F:
            self.fit()
        elif e.key() == Qt.Key_Escape and not self.rects:
            self.backToGrid.emit()
        else:
            super().keyPressEvent(e)


class PixelBar(QtWidgets.QWidget):
    """Strip under the viewport with the values of the pixel under the cursor."""
    def __init__(self):
        super().__init__()
        self.setFixedHeight(34)
        self.swatch = None
        self.pinned = False
        self.items = []   # [(label, value, slot width, colour or None)]

    def set_items(self, items, swatch=None, pinned=False):
        self.items, self.swatch, self.pinned = items, swatch, pinned
        self.update()

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.fillRect(self.rect(), QtGui.QColor(THEME["bg"]))
        p.fillRect(0, 0, self.width(), 1, QtGui.QColor(THEME["border"]))
        fl, fv = QtGui.QFont(FONTS["body"], 9), QtGui.QFont(FONTS["body"], 10)
        fv.setWeight(QtGui.QFont.DemiBold)
        ml = QtGui.QFontMetrics(fl)
        h, x = self.height(), 14
        if not self.items:
            p.setFont(fl)
            p.setPen(QtGui.QColor(THEME["muted"]))
            p.drawText(self.rect().adjusted(14, 0, -14, 0), Qt.AlignVCenter | Qt.AlignLeft,
                       "Hover to read a pixel  ·  Ctrl+click to pin it  ·  Ctrl+Shift+drag to measure an area")
            return
        p.setPen(QtGui.QPen(QtGui.QColor(THEME["accent" if self.pinned else "border_hi"]), 2 if self.pinned else 1))
        p.setBrush(self.swatch or QtGui.QColor(0, 0, 0))
        p.drawRoundedRect(QtCore.QRectF(x, h / 2 - 8, 16, 16), 4, 4)
        x += 28
        items = list(self.items)
        for drop in (("size", "x", "y"), ("from mid",), ("min", "max")):  # not enough room: keep the values that matter most
            if x + sum(ml.horizontalAdvance(i[0]) + 6 + i[2] for i in items) <= self.width():
                break
            items = [i for i in items if not (i[0] in drop or i[0].startswith("from mid") and "from mid" in drop)]
        for label, value, width, col in items:  # fixed slots, so numbers don't jump around
            p.setFont(fl)
            p.setPen(QtGui.QColor(col or THEME["muted"]))
            lw = ml.horizontalAdvance(label)
            p.drawText(QtCore.QRectF(x, 0, lw + 2, h), Qt.AlignVCenter | Qt.AlignLeft, label)
            p.setFont(fv)
            p.setPen(QtGui.QColor(THEME["text"]))
            p.drawText(QtCore.QRectF(x + lw + 6, 0, width, h), Qt.AlignVCenter | Qt.AlignLeft, value)
            x += lw + 6 + width
        note = "Ctrl+right-click to clear"
        if self.pinned and x + ml.horizontalAdvance(note) + 14 <= self.width():
            p.setFont(fl)
            p.setPen(QtGui.QColor(THEME["muted"]))
            p.drawText(self.rect().adjusted(0, 0, -14, 0), Qt.AlignVCenter | Qt.AlignRight, note)


# --------------------------------------------------------------- main window
class PanelWheelFilter(QtCore.QObject):
    """Mouse wheel over a combo box, slider or number field scrolls the side panel instead of changing the value."""
    def __init__(self, scroll):
        super().__init__(scroll)
        self.scroll = scroll

    def eventFilter(self, obj, ev):
        if ev.type() == QtCore.QEvent.Wheel:
            sb = self.scroll.verticalScrollBar()
            sb.setValue(sb.value() - ev.angleDelta().y() // 2)
            return True
        return False


class NoWheelFilter(QtCore.QObject):
    """Ignore the mouse wheel on toolbar combo boxes."""
    def eventFilter(self, obj, ev):
        return ev.type() == QtCore.QEvent.Wheel


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1500, 950)
        self.setAcceptDrops(True)
        self.qs = QtCore.QSettings(APP_NAME, APP_NAME)
        self.pool = QtCore.QThreadPool.globalInstance()
        self._workers = set()

        self.tiles = []
        self.lo, self.hi, self.mid = 0.0, 1.0, 0.5
        self.set_name = ""
        self.src_dir = ""
        self._full_lock = threading.Lock()
        self._full_cache = None
        self._preview_busy = False
        self._queued = None
        self._refit_pending = False
        self._exporting = False
        self._prev_intensity = None

        self.view = ImageView()
        self.view.tileActivated.connect(self.open_tile)
        self.view.backToGrid.connect(lambda: self.b_grid.setChecked(True))

        panel = QtWidgets.QWidget()
        pl = QtWidgets.QVBoxLayout(panel)
        pl.setContentsMargins(22, 20, 22, 20)
        pl.setSpacing(14)
        title = QtWidgets.QLabel("Curvex")
        title.setObjectName("AppTitle")
        sub = QtWidgets.QLabel("CAVITY · CONVEXITY · CURVATURE")
        sub.setObjectName("AppSub")
        texts = QtWidgets.QVBoxLayout()
        texts.setSpacing(0)
        texts.addWidget(title)
        texts.addWidget(sub)
        logo = QtWidgets.QLabel()
        pm = QtGui.QPixmap(os.path.join(resource_dir(), "assets", "curvex_icon.png"))
        if not pm.isNull():
            dpr = self.devicePixelRatioF()
            pm = pm.scaled(int(58 * dpr), int(58 * dpr), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            pm.setDevicePixelRatio(dpr)
            logo.setPixmap(pm)
        head = QtWidgets.QHBoxLayout()
        head.setSpacing(14)
        head.addWidget(logo, 0, Qt.AlignVCenter)
        head.addLayout(texts, 1)
        pl.addLayout(head)

        # --- input
        g, gl = make_section("Input")
        row = QtWidgets.QHBoxLayout()
        b_files = QtWidgets.QPushButton("Open files…")
        b_files.clicked.connect(self.open_files)
        b_dir = QtWidgets.QPushButton("Open folder…")
        b_dir.clicked.connect(self.open_folder)
        row.addWidget(b_files)
        row.addWidget(b_dir)
        gl.addLayout(row)
        self.info = QtWidgets.QLabel("No displacement loaded")
        self.info.setWordWrap(True)
        self.info.setObjectName("Info")
        gl.addWidget(self.info)
        self.load_bar = QtWidgets.QProgressBar()
        self.load_bar.setVisible(False)
        gl.addWidget(self.load_bar)
        pl.addWidget(g)

        # --- curvature
        g, gl = make_section("Curvature")
        self.s_fine_r = ParamSlider("Fine radius", 0.5, 64, 2.0, 2, True,
                                    "Blur radius (px at full res) for small details")
        self.s_fine_w = ParamSlider("Fine weight", 0, 2, 1.0, 2, False, "Contribution of the fine scale")
        self.s_broad_r = ParamSlider("Broad radius", 2, 512, 16.0, 1, True,
                                     "Blur radius (px at full res) for large forms")
        self.s_broad_w = ParamSlider("Broad weight", 0, 2, 0.5, 2, False, "Contribution of the broad scale")
        self.c_inv_h = QtWidgets.QCheckBox("Invert height (swap cavity / convexity)")
        for w in (self.s_fine_r, self.s_fine_w, self.s_broad_r, self.s_broad_w, self.c_inv_h):
            gl.addWidget(w)
        pl.addWidget(g)

        # --- shaping
        g, gl = make_section("Levels")
        row = QtWidgets.QHBoxLayout()
        self.s_int = ParamSlider("Intensity", 0.01, 1e6, 1.0, 3, True, "Multiplier on the curvature")
        b_auto = QtWidgets.QPushButton("Auto")
        b_auto.setObjectName("Small")
        b_auto.setToolTip("Compute intensity from the current tile at full resolution")
        b_auto.clicked.connect(self.auto_level)
        self.b_undo_int = QtWidgets.QPushButton("↺")
        self.b_undo_int.setObjectName("Small")
        self.b_undo_int.setToolTip("Restore the intensity you had before Auto")
        self.b_undo_int.setEnabled(False)
        self.b_undo_int.clicked.connect(self.undo_auto)
        row.addWidget(self.s_int, 1)
        row.addWidget(b_auto)
        row.addWidget(self.b_undo_int)
        gl.addLayout(row)
        self.s_thr = ParamSlider("Threshold", 0, 0.95, 0.0, 3, False, "Values below this become black")
        self.s_gamma = ParamSlider("Gamma", 0.1, 5, 1.0, 2, True, "<1 = brighter / wider, >1 = tighter")
        self.c_inv_cav = QtWidgets.QCheckBox("Invert cavity (white = flat)")
        self.c_inv_conv = QtWidgets.QCheckBox("Invert convexity (white = flat)")
        for w in (self.s_thr, self.s_gamma, self.c_inv_cav, self.c_inv_conv):
            gl.addWidget(w)
        b_reset = QtWidgets.QPushButton("Reset to defaults")
        b_reset.setObjectName("Small")
        b_reset.setToolTip("Default radii, weights and levels, then Auto intensity")
        b_reset.clicked.connect(self.reset_all)
        gl.addWidget(b_reset, 0, Qt.AlignLeft)
        pl.addWidget(g)

        # --- view
        # --- viewport toolbar (built here, placed above the image view)
        self.toolbar = QtWidgets.QWidget()
        self.toolbar.setObjectName("ViewBar")
        tb = QtWidgets.QHBoxLayout(self.toolbar)
        tb.setContentsMargins(12, 8, 12, 8)
        tb.setSpacing(4)
        self.b_grid = QtWidgets.QPushButton("UDIM grid")
        self.b_single = QtWidgets.QPushButton("Single tile")
        self.mode_group = QtWidgets.QButtonGroup(self)
        self.mode_group.setExclusive(True)
        for b in (self.b_grid, self.b_single):
            b.setCheckable(True)
            b.setObjectName("Seg")
            self.mode_group.addButton(b)
            tb.addWidget(b)
        self.b_grid.setChecked(True)
        tb.addSpacing(6)
        self.b_prev = QtWidgets.QPushButton("◀  A")
        self.b_next = QtWidgets.QPushButton("D  ▶")
        for b, tip in ((self.b_prev, "Previous tile (A)"), (self.b_next, "Next tile (D)")):
            b.setObjectName("Nav")
            b.setToolTip(tip)
        self.cb_tile = QtWidgets.QComboBox()
        self.cb_tile.setMinimumContentsLength(5)
        self.cb_tile.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_tile.setToolTip("Tile (A / D to step)")
        tb.addWidget(self.b_prev)
        tb.addWidget(self.cb_tile)
        tb.addWidget(self.b_next)
        tb.addSpacing(6)
        sep = QtWidgets.QFrame()
        sep.setObjectName("ViewSep")
        sep.setFixedSize(1, 22)
        tb.addWidget(sep)
        tb.addSpacing(6)
        # channel: segmented buttons driving a hidden combo (the rest of the code reads cb_chan)
        self.cb_chan = QtWidgets.QComboBox()
        self.cb_chan.addItems(["Cavity", "Convexity", "Curvature", "Packed RGB", "Source"])
        self.cb_chan.setVisible(False)
        tb.addWidget(self.cb_chan)
        self.chan_group = QtWidgets.QButtonGroup(self)
        self.chan_group.setExclusive(True)
        self.chan_btns = []
        for k in range(self.cb_chan.count()):
            b = QtWidgets.QPushButton(self.cb_chan.itemText(k))
            b.setCheckable(True)
            b.setObjectName("Seg")
            self.chan_group.addButton(b, k)
            self.chan_btns.append(b)
            tb.addWidget(b)
        self.chan_btns[0].setChecked(True)
        self.chan_group.idClicked.connect(self.cb_chan.setCurrentIndex)
        self.cb_chan.currentIndexChanged.connect(lambda k: self.chan_btns[k].setChecked(True))
        # isolate a single channel of the packed RGB
        self.iso_box = QtWidgets.QFrame(self.view)
        self.iso_box.setObjectName("IsoPanel")
        ib = QtWidgets.QVBoxLayout(self.iso_box)
        ib.setContentsMargins(6, 6, 6, 6)
        ib.setSpacing(5)
        self.iso_group = QtWidgets.QButtonGroup(self)
        self.iso_group.setExclusive(True)
        self.iso_btns = []
        for k, (txt, col) in enumerate((("RGB", None), ("R", "#d86a5a"), ("G", "#7fb07a"), ("B", "#6f9fd8"))):
            b = QtWidgets.QPushButton(txt)
            b.setCheckable(True)
            b.setObjectName("Iso")
            if col:
                b.setStyleSheet(f"QPushButton#Iso {{ color: {col}; font-weight: 700; }}")
            b.setToolTip("Show all channels" if k == 0 else f"Show only the {txt} channel")
            self.iso_group.addButton(b, k)
            self.iso_btns.append(b)
            ib.addWidget(b)
        self.iso_btns[0].setChecked(True)
        self.iso_group.idClicked.connect(lambda _k: self.request_preview())
        self.view.overlay = self.iso_box
        self.cb_chan.currentIndexChanged.connect(
            lambda _k: (self.iso_box.setVisible(self.cb_chan.currentText() == "Packed RGB"), self.view.place_overlay()))
        self.iso_box.setVisible(False)
        self._bar_compact = False
        self.toolbar.installEventFilter(self)
        tb.addStretch(1)
        lab_res = QtWidgets.QLabel("Preview")
        lab_res.setObjectName("ViewLabel")
        self.lab_res = lab_res
        self.cb_res = QtWidgets.QComboBox()
        self.cb_res.addItems(["1K", "2K", "Full"])
        self.cb_res.setCurrentIndex(1)
        self.cb_res.setToolTip("Single tile preview resolution. Full refines after you stop dragging.")
        lab_res.setVisible(False)
        self.cb_res.setToolTip("Preview resolution of the single tile view. Full refines after you stop dragging.")
        tb.addWidget(self.cb_res)
        # preview resolution only matters for the single tile view
        sp = self.cb_res.sizePolicy()
        sp.setRetainSizeWhenHidden(True)
        self.cb_res.setSizePolicy(sp)
        self.cb_res.setVisible(False)
        self.b_single.toggled.connect(self.cb_res.setVisible)

        # --- export
        g, gl = make_section("Export", form=True)
        maps_row = QtWidgets.QHBoxLayout()
        self.c_exp = {}
        for m in MAP_NAMES:
            c = QtWidgets.QCheckBox(m.capitalize())
            c.setChecked(self.qs.value(f"exp_{m}", m != "curvature", type=bool))
            self.c_exp[m] = c
            maps_row.addWidget(c)
        gl.addRow("Maps", maps_row)
        self.c_pack = QtWidgets.QCheckBox("Packed RGB  (one file, a map per channel)")
        self.c_pack.setChecked(self.qs.value("exp_packed", False, type=bool))
        self.c_pack.setToolTip("One RGB file with a different map in each channel")
        gl.addRow("", self.c_pack)
        pack_grid = QtWidgets.QGridLayout()
        pack_grid.setHorizontalSpacing(8)
        pack_grid.setVerticalSpacing(6)
        pack_grid.setColumnStretch(2, 1)
        self.cb_pack, self.slot_labels, self.slot_btns = [], [], []
        self.slots = [None, None, None]
        defaults = ("cavity", "convexity", "curvature")
        for i, (ch, d) in enumerate(zip("RGB", defaults)):
            lab = QtWidgets.QLabel(ch)
            lab.setStyleSheet({"R": "color:#d86a5a;", "G": "color:#7fb07a;", "B": "color:#6f9fd8;"}[ch] + "font-weight:700;")
            lab.setFixedWidth(14)
            cb = QtWidgets.QComboBox()
            cb.addItems([c.capitalize() for c in PACK_CHOICES])
            cb.setCurrentText(str(self.qs.value(f"pack_{ch}", d)).capitalize())
            cb.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(8)
            info = QtWidgets.QLabel()
            info.setObjectName("SlotInfo")
            info.setAlignment(Qt.AlignCenter)

            b_set = QtWidgets.QPushButton("Set")
            b_set.setObjectName("Small")
            b_set.setToolTip(f"Save the current settings into the {ch} channel")
            b_clr = QtWidgets.QPushButton("✕")
            b_clr.setObjectName("Small")
            b_clr.setToolTip(f"{ch} channel follows the current settings again")
            b_edit = QtWidgets.QPushButton("Edit")
            b_edit.setObjectName("Small")
            b_edit.setToolTip(f"Load the {ch} channel settings into the sliders")
            b_edit.clicked.connect(lambda _=False, k=i: self.load_slot(k))
            b_set.clicked.connect(lambda _=False, k=i: self.set_slot(k))
            b_clr.clicked.connect(lambda _=False, k=i: self.clear_slot(k))
            for b in (b_edit, b_clr):
                sp = b.sizePolicy()
                sp.setRetainSizeWhenHidden(True)
                b.setSizePolicy(sp)
            for col, wdg in enumerate((lab, cb, info, b_set, b_edit, b_clr)):
                pack_grid.addWidget(wdg, i, col)
            self.cb_pack.append(cb)
            self.slot_labels.append(info)
            self.slot_btns.append((b_set, b_edit, b_clr))
            raw = self.qs.value(f"slot_{ch}", "")
            if raw:
                try:
                    data = json.loads(raw)
                    known = {f.name for f in fields(Settings)}
                    self.slots[i] = Settings(**{k: v for k, v in data.items() if k in known})
                except Exception:
                    self.slots[i] = None
        self.pack_box = QtWidgets.QWidget()
        self.pack_box.setLayout(pack_grid)
        pack_grid.setContentsMargins(0, 2, 0, 4)
        gl.addRow("", self.pack_box)
        self.c_pack.toggled.connect(lambda on: self._update_slots())
        self._update_slots()
        self.cb_fmt = QtWidgets.QComboBox()
        self.cb_fmt.addItems(list(EXPORT_FORMATS))
        self.cb_fmt.setCurrentText(self.qs.value("format", "PNG 16-bit"))
        self.cb_fmt.setToolTip("EXR keeps full float precision; PNG / TIFF 16-bit are much lighter and plenty for masks")
        gl.addRow("Format", self.cb_fmt)
        self.cb_size = QtWidgets.QComboBox()
        self.cb_size.setToolTip("Export the maps at the original resolution or downsized")
        self.cb_size.addItem("Original", 0)
        self.cb_size.currentIndexChanged.connect(self._update_example)
        gl.addRow("Size", self.cb_size)
        out_row = QtWidgets.QHBoxLayout()
        self.e_out = QtWidgets.QLineEdit()
        self.e_out.setPlaceholderText("Same folder as the input")
        b_out = QtWidgets.QPushButton("…")
        b_out.setFixedWidth(34)
        b_out.setObjectName("Small")
        b_out.clicked.connect(self.pick_out_dir)
        out_row.setSpacing(10)
        out_row.addWidget(self.e_out, 1)
        out_row.addWidget(b_out)
        gl.addRow("Folder", out_row)
        self.e_base = QtWidgets.QLineEdit()
        self.e_base.setPlaceholderText("Name of the input files")
        self.e_base.setToolTip("Base name used for {name}, e.g. Dragon")
        gl.addRow("Name", self.e_base)
        ver_row = QtWidgets.QHBoxLayout()
        ver_row.setSpacing(10)
        self.c_ver = QtWidgets.QCheckBox("Add version")
        self.c_ver.setChecked(self.qs.value("ver_on", False, type=bool))
        self.sp_ver = VersionSpin()
        self.sp_ver.setValue(int(self.qs.value("ver_num", 1)))
        self.sp_ver.setEnabled(self.c_ver.isChecked())
        self.c_ver.toggled.connect(self.sp_ver.setEnabled)
        self.c_ver.toggled.connect(self._update_example)
        self.sp_ver.valueChanged.connect(self._update_example)
        ver_row.addWidget(self.c_ver)
        ver_row.addWidget(self.sp_ver)
        ver_row.addStretch(1)
        gl.addRow("Version", ver_row)
        self.cb_scope = QtWidgets.QComboBox()
        self.cb_scope.addItems(["All tiles", "Current tile"])
        self.cb_scope.currentIndexChanged.connect(self._update_example)
        gl.addRow("Tiles", self.cb_scope)
        self.l_example = QtWidgets.QLabel("")
        self.l_example.setObjectName("ExportSummary")
        self.l_example.setWordWrap(True)
        gl.addRow(self.l_example)
        self.b_export = QtWidgets.QPushButton("EXPORT")
        self.b_export.setObjectName("Primary")
        self.b_export.setMinimumHeight(40)
        self.b_export.clicked.connect(self.export)
        gl.addRow(self.b_export)
        self.exp_bar = QtWidgets.QProgressBar()
        self.exp_bar.setVisible(False)
        gl.addRow(self.exp_bar)
        pl.addWidget(g)
        pl.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(510)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        panel.setObjectName("Panel")
        scroll.setObjectName("PanelScroll")
        scroll.setMaximumWidth(600)

        self._wheel_filter = PanelWheelFilter(scroll)
        for wdg in panel.findChildren(QtWidgets.QWidget):
            if isinstance(wdg, (QtWidgets.QComboBox, QtWidgets.QAbstractSpinBox, QtWidgets.QSlider)):
                wdg.installEventFilter(self._wheel_filter)
                wdg.setFocusPolicy(Qt.StrongFocus)
        self._bar_filter = NoWheelFilter(self)
        for wdg in (self.cb_tile, self.cb_res, self.cb_chan):
            wdg.installEventFilter(self._bar_filter)
        split = QtWidgets.QSplitter()
        split.setHandleWidth(1)
        split.setChildrenCollapsible(False)  # the side panel can be resized but never collapses
        split.addWidget(scroll)
        view_box = QtWidgets.QWidget()
        vb = QtWidgets.QVBoxLayout(view_box)
        vb.setContentsMargins(0, 0, 0, 0)
        vb.setSpacing(0)
        vb.addWidget(self.toolbar)
        vb.addWidget(self.view, 1)
        self.pixbar = PixelBar()
        vb.addWidget(self.pixbar)
        self._hover, self._shown, self._warming = None, None, set()
        self._pin = None   # (tile path, u0, v0, u1, v1)
        self.view.hovered.connect(self._on_hover)
        self.view.sampled.connect(self._on_sample)
        split.addWidget(view_box)
        split.setStretchFactor(1, 1)
        split.setSizes([560, 1040])
        self.setCentralWidget(split)
        self.status = self.statusBar()
        self.status.setSizeGripEnabled(False)
        self.l_render = QtWidgets.QLabel("")  # preview info on the right, so it never hides the messages
        self.status.addPermanentWidget(self.l_render)

        self.b_prev.clicked.connect(lambda: self.step_tile(-1))
        self.b_next.clicked.connect(lambda: self.step_tile(1))
        for key, d in (("A", -1), ("D", 1), ("Left", -1), ("Right", 1)):
            sc_ = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            sc_.setContext(Qt.WindowShortcut)
            sc_.activated.connect(lambda d=d: self.step_tile(d, only_single=True))

        # timers
        self._debounce = QtCore.QTimer(self, singleShot=True, interval=10)
        self._debounce.timeout.connect(lambda: self._start_preview("fast"))
        self._refine = QtCore.QTimer(self, singleShot=True, interval=400)
        self._refine.timeout.connect(lambda: self._start_preview("full"))

        # connections
        for w in (self.s_fine_r, self.s_fine_w, self.s_broad_r, self.s_broad_w,
                  self.s_int, self.s_thr, self.s_gamma):
            w.valueChanged.connect(lambda *_: self.request_preview())
        for c in (self.c_inv_h, self.c_inv_cav, self.c_inv_conv):
            c.toggled.connect(lambda *_: self.request_preview())
        self.cb_chan.currentIndexChanged.connect(lambda *_: self.request_preview())
        self.cb_res.currentIndexChanged.connect(lambda *_: self.request_preview())
        self.cb_tile.currentIndexChanged.connect(self._tile_changed)
        self.b_grid.toggled.connect(lambda on: on and self.request_preview(refit=True))
        self.b_single.toggled.connect(lambda on: on and self.request_preview(refit=True))
        self.e_base.textChanged.connect(self._update_example)
        self.cb_fmt.currentIndexChanged.connect(self._update_example)
        for c in self.c_exp.values():
            c.toggled.connect(self._update_example)
        self.c_pack.toggled.connect(self._update_example)
        for cb in self.cb_pack:
            cb.currentIndexChanged.connect(lambda *_: self.cb_chan.currentText() == "Packed RGB" and self.request_preview())

    # ------------------------------------------------------------ helpers
    def settings(self):
        return Settings(
            fine_radius=self.s_fine_r.value(), fine_weight=self.s_fine_w.value(),
            broad_radius=self.s_broad_r.value(), broad_weight=self.s_broad_w.value(),
            invert_height=self.c_inv_h.isChecked(), intensity=self.s_int.value(),
            threshold=self.s_thr.value(), gamma=self.s_gamma.value(),
            invert_cavity=self.c_inv_cav.isChecked(), invert_convexity=self.c_inv_conv.isChecked())

    def run(self, fn, *args, done=None, error=None, progress=None, **kwargs):
        w = Worker(fn, *args, **kwargs)
        self._workers.add(w)

        def _done(res):
            self._workers.discard(w)
            if done:
                done(res)

        def _err(msg):
            self._workers.discard(w)
            if error:
                error(msg)
            else:
                QtWidgets.QMessageBox.critical(self, APP_NAME, msg)

        w.signals.done.connect(_done)
        w.signals.error.connect(_err)
        if progress:
            w.signals.progress.connect(progress)
        self.pool.start(w)

    def get_full(self, tile):
        """Full-resolution height of a tile (the last one is cached, keyed by file)."""
        with self._full_lock:
            if self._full_cache and self._full_cache[0] == tile.path:
                return self._full_cache[1]
        arr = read_height(tile.path)
        with self._full_lock:
            self._full_cache = (tile.path, arr)
        return arr

    # ------------------------------------------------------- pixel readout
    def _on_sample(self, smp):
        r = self._shown
        if smp is None or r is None:
            self._pin = None
        else:
            self._pin = (r["tiles"][max(smp[0], 0)].path,) + tuple(smp[1:])
        self._refresh_readout()

    def _on_hover(self, hit):
        self._hover = hit
        self._refresh_readout()

    def _refresh_readout(self):
        """Pinned sample if its tile is on screen, otherwise the pixel under the cursor."""
        r, smp, pinned = self._shown, None, False
        if r is not None and self._pin is not None:
            for k, t in enumerate(r["tiles"]):
                if t.path == self._pin[0]:
                    smp, pinned = (k if r["rects"] else -1,) + self._pin[1:], True
        if self.view.marker != smp:
            self.view.marker = smp
            self.view.update()
        if smp is None and r is not None and self._hover is not None:
            smp = self._hover + self._hover[1:]
        if smp is None:
            self.pixbar.set_items([])
            return
        i, u0, v0, u1, v1 = smp
        t = r["tiles"][max(i, 0)]
        area = (u0, v0) != (u1, v1)

        def cut(a):  # the sampled pixels of any resolution of this tile
            h, w = a.shape[:2]
            x0, y0 = min(int(u0 * w), w - 1), min(int(v0 * h), h - 1)
            x1, y1 = (max(x0 + 1, math.ceil(u1 * w)), max(y0 + 1, math.ceil(v1 * h))) if area else (x0 + 1, y0 + 1)
            return a[y0:y1, x0:x1], x0, y0

        # source height: exact when the full-resolution tile is in memory
        cached = self._full_cache
        full = cached[1] if cached and cached[0] == t.path else None
        src = full if full is not None and full.shape == (t.h, t.w) else t.mid
        exact = src.shape == (t.h, t.w)
        if i < 0 and not exact:
            self._warm_full(t)
        hv = cut(src)[0]
        height, e = float(hv.mean(dtype=np.float64)), "" if exact else "≈ "
        # displayed map, sampled from the preview itself
        a = r["vals"][max(i, 0)]
        mv = cut(a)[0].astype(np.float32)
        px = np.atleast_1d(mv.reshape(-1, *mv.shape[2:]).mean(axis=0))
        q = "" if a.shape[:2] == (t.h, t.w) else "≈ "
        c = [int(round(255 * min(max(float(k), 0.0), 1.0))) for k in px]
        items = [(t.label, "", 10, THEME["accent"])]
        if area:
            items += [("size", f"{max(1, round((u1 - u0) * t.w))}×{max(1, round((v1 - v0) * t.h))}", 84, None),
                      ("Source avg", f"{e}{height:.5f}", 74, None),
                      ("min", f"{float(hv.min()):.5f}", 64, None), ("max", f"{float(hv.max()):.5f}", 64, None)]
        else:
            x, y = min(int(u0 * t.w), t.w - 1), min(int(v0 * t.h), t.h - 1)
            # y counts from the bottom, like Nuke and UVs
            items += [("x", str(x), 42, None), ("y", str(t.h - 1 - y), 42, None),
                      ("Source value", f"{e}{height:.5f}", 74, None)]
        items.append((f"from mid {self.mid:g}", f"{height - self.mid:+.5f}", 74, None))
        if area:
            pass  # a mask average mixes cavities and flat areas: it says nothing useful
        elif r["chan"] == "packed rgb":
            cols = (("R", "#d86a5a"), ("G", "#7fb07a"), ("B", "#6f9fd8"))
            cols = cols if px.size == 3 else (cols[r["iso"] - 1],)
            items += [(n, q + f"{float(k):.3f}", 52, col) for (n, col), k in zip(cols, px)]
        elif r["chan"] != "source":
            items.append((r["chan"].capitalize(), q + f"{float(px[0]):.3f}", 60, None))
        self.pixbar.set_items(items, QtGui.QColor(*(c if len(c) == 3 else c * 3)), pinned)

    def _warm_full(self, t):
        """Read the full-resolution tile in the background, then refresh the readout with exact values."""
        if t.path in self._warming:
            return
        self._warming.add(t.path)

        def end(*_):
            self._warming.discard(t.path)
            self._on_hover(self.view.hit(self.view._mouse))

        self.run(lambda progress: self.get_full(t) is not None, done=end,
                 error=lambda _m: None)  # leave the path in the set: don't retry a broken file

    def current_index(self):
        return max(0, self.cb_tile.currentIndex())

    # ------------------------------------------------------------- loading
    def open_files(self):
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Open displacement", self.qs.value("last_dir", ""),
            "Images (*.exr *.tif *.tiff *.png)")
        if files:
            self.load(files)

    def open_folder(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Open UDIM folder", self.qs.value("last_dir", ""))
        if d:
            self.load([d])

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.load(paths)

    def load(self, paths):
        if self.load_bar.isVisible():
            self.status.showMessage("Still loading the previous set…")
            return
        name, entries = gather_set(paths)
        if not entries:
            QtWidgets.QMessageBox.warning(self, APP_NAME, "No EXR / TIFF / PNG found.")
            return
        self.src_dir = os.path.dirname(entries[0][2])
        self.qs.setValue("last_dir", self.src_dir)
        self.set_name = name
        self.load_bar.setVisible(True)
        self.load_bar.setRange(0, len(entries))
        self.load_bar.setValue(0)
        self.info.setText(f"Loading {len(entries)} file(s)…")

        def prog(i, n, msg):
            self.load_bar.setValue(i)
            if msg:
                self.status.showMessage(msg)

        def err(msg):
            self.load_bar.setVisible(False)
            self.info.setText("Load failed")
            QtWidgets.QMessageBox.critical(self, APP_NAME, msg)

        self.run(load_tiles, entries, done=self._loaded, error=err, progress=prog)

    def _loaded(self, res):
        tiles, lo, hi, first_full, first_path = res
        self.tiles, self.lo, self.hi = tiles, lo, hi
        self.mid = guess_midpoint(tiles)
        self._warming.clear()
        self._pin = None
        self._prev_intensity = None
        self.b_undo_int.setEnabled(False)
        with self._full_lock:
            self._full_cache = (first_path, first_full)
        self.load_bar.setVisible(False)
        self.status.showMessage(f"{len(tiles)} tile(s) loaded")
        self._fill_sizes()
        sizes = sorted({f"{t.w}×{t.h}" for t in tiles})
        self.info.setText(f"<b>{self.set_name}</b><br>{len(tiles)} tile(s) · {', '.join(sizes)}"
                          f"<br>source min {min(t.vmin for t in tiles):.4f} · max {max(t.vmax for t in tiles):.4f}"
                          f" · mid {self.mid:g}")
        self.e_base.setText(self.set_name if all(t.udim is not None for t in tiles) or len(tiles) == 1 else "")
        self.cb_tile.blockSignals(True)
        self.cb_tile.clear()
        self.cb_tile.addItems([t.label for t in tiles])
        self.cb_tile.blockSignals(False)
        (self.b_grid if len(tiles) > 1 else self.b_single).setChecked(True)
        self._update_example()
        # auto level on the first tile, then preview
        s = self.settings()
        self.run(lambda progress: auto_intensity(first_full, s, lo, hi),
                 done=lambda r: (self.s_int.setValue(r[0], emit=False), self.request_preview(refit=True)))

    def auto_level(self):
        if not self.tiles:
            return
        t = self.tiles[self.current_index()]
        s, lo, hi = self.settings(), self.lo, self.hi
        before = self.s_int.value()
        self.status.showMessage("Auto level…")

        def job(progress):
            return auto_intensity(self.get_full(t), s, lo, hi)

        def done(r):
            v, frac = r
            if frac == 0.0:
                self.status.showMessage(f"Tile {t.label} is flat: intensity unchanged. "
                                        "Pick a tile with detail and press Auto.")
                return
            self._prev_intensity = before
            self.s_int.setValue(v)
            self.b_undo_int.setEnabled(True)
            self.status.showMessage(f"Intensity {v:.3g} from tile {t.label} "
                                    f"({frac * 100:.0f}% of the pixels have detail)")

        self.run(job, done=done)

    def undo_auto(self):
        if self._prev_intensity is not None:
            self.s_int.setValue(self._prev_intensity)
            self._prev_intensity = None
            self.b_undo_int.setEnabled(False)

    def reset_all(self):
        d = Settings()
        for w, v in ((self.s_fine_r, d.fine_radius), (self.s_fine_w, d.fine_weight),
                     (self.s_broad_r, d.broad_radius), (self.s_broad_w, d.broad_weight),
                     (self.s_thr, d.threshold), (self.s_gamma, d.gamma)):
            w.setValue(v, emit=False)
        for c in (self.c_inv_h, self.c_inv_cav, self.c_inv_conv):
            c.blockSignals(True)
            c.setChecked(False)
            c.blockSignals(False)
        if self.tiles:
            self.auto_level()
        else:
            self.s_int.setValue(d.intensity, emit=False)

    # ------------------------------------------------------------- preview
    def _tile_changed(self, i):
        self._update_example()
        if self.b_single.isChecked():
            self.request_preview(refit=True)
        else:
            self.b_single.setChecked(True)

    # ----- responsive viewport toolbar: channel buttons collapse into a menu when space is short
    def eventFilter(self, obj, ev):
        if obj is getattr(self, "toolbar", None) and ev.type() == QtCore.QEvent.Resize:
            if ev.size().width() != ev.oldSize().width():
                self._fit_toolbar()
        return super().eventFilter(obj, ev)

    def _apply_bar_mode(self, compact):
        for b in self.chan_btns:
            b.setVisible(not compact)
        self.cb_chan.setVisible(compact)
        self.b_grid.setText("Grid" if compact else "UDIM grid")
        self.b_single.setText("Tile" if compact else "Single tile")

    def _measure_toolbar(self):
        """Measure the toolbar width in both modes once (no repaint), cache it."""
        self.toolbar.setUpdatesEnabled(False)
        try:
            self._apply_bar_mode(True)
            compact_w = self.toolbar.layout().minimumSize().width()
            self._apply_bar_mode(False)
            full_w = self.toolbar.layout().minimumSize().width()
            self.toolbar.setMinimumWidth(compact_w)
            self._bar_need = full_w
            self._apply_bar_mode(self._bar_compact)
        finally:
            self.toolbar.setUpdatesEnabled(True)

    def _fit_toolbar(self):
        if getattr(self, "_bar_need", None) is None:
            self._measure_toolbar()
        w = self.toolbar.width()
        # hysteresis: avoid toggling back and forth around the threshold
        compact = w < self._bar_need if not self._bar_compact else w < self._bar_need + 12
        if compact != self._bar_compact:
            self._bar_compact = compact
            self.toolbar.setUpdatesEnabled(False)
            self._apply_bar_mode(compact)
            self.toolbar.setUpdatesEnabled(True)

    def showEvent(self, e):
        super().showEvent(e)
        if not getattr(self, "_screen_hooked", False) and self.windowHandle() is not None:
            self._screen_hooked = True
            self.windowHandle().screenChanged.connect(lambda *_: (self._remeasure_toolbar()))

    def closeEvent(self, e):
        if self._exporting and QtWidgets.QMessageBox.question(
                self, APP_NAME, "An export is still running. Quit anyway?") != QtWidgets.QMessageBox.Yes:
            e.ignore()
            return
        super().closeEvent(e)

    def _remeasure_toolbar(self):
        self._bar_need = None
        QtCore.QTimer.singleShot(0, self._fit_toolbar)

    def step_tile(self, d, only_single=False):
        if not self.tiles:
            return
        if only_single and not self.b_single.isChecked():
            return
        i = min(max(self.current_index() + d, 0), len(self.tiles) - 1)
        if i != self.current_index() or not self.b_single.isChecked():
            self.open_tile(i)

    def open_tile(self, i):
        self.cb_tile.blockSignals(True)
        self.cb_tile.setCurrentIndex(i)
        self.cb_tile.blockSignals(False)
        self._update_example()
        if self.b_single.isChecked():
            self.request_preview(refit=True)
        else:
            self.b_single.setChecked(True)

    def request_preview(self, refit=False):
        if not self.tiles:
            return
        self._refit_pending = self._refit_pending or refit
        self._debounce.start()
        if self.b_single.isChecked() and self.cb_res.currentText() == "Full":
            self._refine.start()
        else:
            self._refine.stop()

    def _start_preview(self, level):
        if self._preview_busy:
            self._queued = level
            return
        self._preview_busy = True
        mode = "single" if self.b_single.isChecked() else "grid"
        res = self.cb_res.currentText()
        if level == "fast":
            res = "2K" if res == "Full" else res
        tiles = [self.tiles[self.current_index()]] if mode == "single" else list(self.tiles)
        refit, self._refit_pending = self._refit_pending, False
        job = dict(mode=mode, tiles=tiles, lo=self.lo, hi=self.hi, refit=refit, res=res, s=self.settings(),
                   chan=self.cb_chan.currentText().lower(), pack=self.pack(), slots=list(self.slots),
                   iso=self.iso_group.checkedId())
        self.run(self._render, job, done=self._preview_done, error=self._preview_error)

    @staticmethod
    def _iso(arr, job):
        if job["chan"] == "packed rgb" and job.get("iso", 0) > 0 and arr.ndim == 3:
            return np.ascontiguousarray(arr[..., job["iso"] - 1])
        return arr

    def _render(self, job, progress):
        t0 = time.perf_counter()
        s, chan, tiles, lo, hi = job["s"], job["chan"], job["tiles"], job["lo"], job["hi"]
        if job["mode"] == "single":
            t = tiles[0]
            if job["res"] == "Full":
                h = self.get_full(t)
            elif job["res"] == "1K":
                h = downsize(t.mid, 1024)
            else:
                h = t.mid
            a = self._iso(compute_channel(h, s, h.shape[1] / t.w, lo, hi, chan, job["pack"], job["slots"]), job)
            img = to_u8(a)
            vals = [a.astype(np.float16)]  # kept for the pixel readout
            rects, labels = [], []
            res_txt = f"{h.shape[1]}×{h.shape[0]}"
        else:
            cell = max(max(t.grid.shape) for t in tiles)
            us = [t.pos[0] for t in tiles]
            vs = [t.pos[1] for t in tiles]
            umin, umax, vmin, vmax = min(us), max(us), min(vs), max(vs)
            gap = 6
            cols, rows = umax - umin + 1, vmax - vmin + 1
            shape = (rows * cell + (rows + 1) * gap, cols * cell + (cols + 1) * gap)
            img = np.full(shape + ((3,) if chan == "packed rgb" and job.get("iso", 0) == 0 else ()), 14, np.uint8)
            rects, labels, vals = [], [], []
            for t in tiles:
                h = t.grid
                a = self._iso(compute_channel(h, s, h.shape[1] / t.w, lo, hi, chan, job["pack"], job["slots"]), job)
                tile = to_u8(a)
                vals.append(a.astype(np.float16))
                x = gap + (t.pos[0] - umin) * (cell + gap)
                y = gap + (vmax - t.pos[1]) * (cell + gap)
                th, tw = tile.shape[:2]
                img[y:y + th, x:x + tw] = tile
                rects.append((x, y, tw, th))
                labels.append(t.label)
            res_txt = f"{len(tiles)} tiles"
        ms = (time.perf_counter() - t0) * 1000
        return dict(img=np.ascontiguousarray(img), rects=rects, labels=labels, tiles=tiles, vals=vals,
                    chan=chan, iso=job["iso"], refit=job["refit"],
                    info=f"{job['mode']} · {chan} · {res_txt} · {ms:.0f} ms")

    def _update_shortcut_hints(self):
        if not self.tiles:
            self.view.shortcuts = []
        elif self.b_single.isChecked():
            self.view.shortcuts = [(("A", "D"), "prev / next tile"), (("2×click",), "back to grid"),
                                   (("F",), "fit"), (("Wheel",), "zoom")]
        else:
            self.view.shortcuts = [(("2×click",), "open a tile"), (("F",), "fit"), (("Wheel",), "zoom")]
        self.view.update()

    def _preview_done(self, r):
        self._update_shortcut_hints()
        img = r["img"]
        h, w = img.shape[:2]
        if img.ndim == 3:
            q = QtGui.QImage(img.data, w, h, w * 3, QtGui.QImage.Format_RGB888).copy()
        else:
            q = QtGui.QImage(img.data, w, h, w, QtGui.QImage.Format_Grayscale8).copy()
        self.view.set_image(q, r["rects"], r["labels"], refit=r["refit"])
        self._shown = r
        self.view.emit_hover()
        self.l_render.setText(r["info"])
        self._preview_busy = False
        if self._queued:
            lvl, self._queued = self._queued, None
            self._start_preview(lvl)

    def _preview_error(self, msg):
        self._preview_busy = False
        self._queued = None
        QtWidgets.QMessageBox.critical(self, APP_NAME, msg)

    # -------------------------------------------------------------- export
    def pick_out_dir(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Output folder", self.e_out.text() or self.src_dir)
        if d:
            self.e_out.setText(d)

    def template(self):
        ver = f"_v{self.sp_ver.value():03d}" if self.c_ver.isChecked() else ""
        return "{name}_{map}" + ver + ".{udim}"

    def export_tiles(self):
        if self.cb_scope.currentIndex() == 1 and self.tiles:
            return [self.tiles[self.current_index()]]
        return list(self.tiles)

    def _update_scope_labels(self):
        if not self.tiles:
            return
        self.cb_scope.setItemText(0, f"All tiles ({len(self.tiles)})")
        self.cb_scope.setItemText(1, f"Current tile ({self.tiles[self.current_index()].label})")

    def out_name(self, t):
        base = clean_name(self.e_base.text().strip())
        if not base:
            return t.name
        if t.udim is None and len(self.tiles) > 1:  # several separate files: keep each own name
            return f"{base}_{t.name}"
        return base

    def pack(self):
        return tuple(cb.currentText().lower() for cb in self.cb_pack)

    # ----- per-channel settings for packed RGB
    def _update_slots(self):
        self.pack_box.setVisible(self.c_pack.isChecked())
        for i, (info, (b_set, b_edit, b_clr)) in enumerate(zip(self.slot_labels, self.slot_btns)):
            st = self.slots[i]
            b_edit.setVisible(st is not None)
            b_clr.setVisible(st is not None)
            if st is None:
                info.setText("LIVE")
                info.setProperty("custom", False)
                info.setToolTip("Uses the current slider settings. Press Set to give this channel its own settings.")
            else:
                info.setText(settings_summary(st))
                info.setProperty("custom", True)
                info.setToolTip("\n".join(f"{k}: {v}" for k, v in asdict(st).items()))
            info.setStyleSheet("")
            info.style().unpolish(info)
            info.style().polish(info)
            self.qs.setValue(f"slot_{'RGB'[i]}", json.dumps(asdict(st)) if st else "")

    def set_slot(self, i):
        self.slots[i] = self.settings()
        self._update_slots()
        self.status.showMessage(f"{'RGB'[i]} channel: settings saved")
        if self.cb_chan.currentText() == "Packed RGB":
            self.request_preview()

    def clear_slot(self, i):
        self.slots[i] = None
        self._update_slots()
        if self.cb_chan.currentText() == "Packed RGB":
            self.request_preview()

    def load_slot(self, i):
        st = self.slots[i]
        if st is None:
            return
        for wdg, v in ((self.s_fine_r, st.fine_radius), (self.s_fine_w, st.fine_weight),
                       (self.s_broad_r, st.broad_radius), (self.s_broad_w, st.broad_weight),
                       (self.s_int, st.intensity), (self.s_thr, st.threshold), (self.s_gamma, st.gamma)):
            wdg.setValue(v, emit=False)
        for c, v in ((self.c_inv_h, st.invert_height), (self.c_inv_cav, st.invert_cavity),
                     (self.c_inv_conv, st.invert_convexity)):
            c.blockSignals(True)
            c.setChecked(v)
            c.blockSignals(False)
        name = self.cb_pack[i].currentText()
        if name.lower() in MAP_NAMES:
            self.cb_chan.setCurrentText(name)
        self.status.showMessage(f"{'RGB'[i]} channel settings loaded: adjust, then press Set again")
        self.request_preview()

    def export_maps(self):
        maps = [m for m, c in self.c_exp.items() if c.isChecked()]
        if self.c_pack.isChecked():
            maps.append("packed")
        return maps

    SIZES = ((8192, "8K"), (4096, "4K"), (2048, "2K"), (1024, "1K"), (512, "512"))

    def _fill_sizes(self):
        """Offer the original size plus every standard size smaller than the largest input tile."""
        biggest = max(max(t.w, t.h) for t in self.tiles)
        self.cb_size.blockSignals(True)
        self.cb_size.clear()
        self.cb_size.addItem(f"Original  ({biggest} px)", 0)
        for px, name in self.SIZES:
            if px < biggest:
                self.cb_size.addItem(f"{name}  ({px} px)", px)
        self.cb_size.setCurrentIndex(0)  # always start at the input resolution
        self.cb_size.blockSignals(False)

    def export_size(self):
        return int(self.cb_size.currentData() or 0)

    def _update_example(self, *_):
        if not self.tiles:
            self.l_example.setText("")
            return
        ext = EXPORT_FORMATS[self.cb_fmt.currentText()][0]
        maps = self.export_maps()
        self._update_scope_labels()
        tiles = self.export_tiles()
        t = tiles[0]
        if not maps:
            self.l_example.setText("Select at least one map")
            return
        n = len(maps) * len(tiles)
        ex = build_output_name(self.template(), self.out_name(t), maps[0], t.udim, ext)
        size = self.export_size()
        px = min(size, max(t.w, t.h)) if size else max(t.w, t.h)
        fmt = self.cb_fmt.currentText()
        self.l_example.setText(
            f"<span style='color:{THEME['accent']}; font-weight:700;'>{n} files</span>"
            f"<span style='color:{THEME['muted']};'>  ·  {len(tiles)} tile(s) × {', '.join(maps)}  ·  {px} px  ·  {fmt}</span><br>"
            f"<span style='color:{THEME['text']};'>{ex}</span>")

    def export(self):
        if not self.tiles or self._exporting:
            return
        maps = self.export_maps()
        if not maps:
            QtWidgets.QMessageBox.warning(self, APP_NAME, "Select at least one map to export.")
            return
        ext, kind = EXPORT_FORMATS[self.cb_fmt.currentText()]
        outdir = self.e_out.text().strip() or self.src_dir
        tpl = self.template()
        self.qs.setValue("format", self.cb_fmt.currentText())
        self.qs.setValue("ver_on", self.c_ver.isChecked())
        self.qs.setValue("ver_num", self.sp_ver.value())
        sel = self.export_tiles()
        target = self.export_size()
        for m, c in self.c_exp.items():
            self.qs.setValue(f"exp_{m}", c.isChecked())
        self.qs.setValue("exp_packed", self.c_pack.isChecked())
        pack = self.pack()
        slots = list(self.slots)
        for ch, v in zip("RGB", pack):
            self.qs.setValue(f"pack_{ch}", v)

        names = {id(t): self.out_name(t) for t in sel}
        jobs = [(t, m, os.path.join(outdir, build_output_name(tpl, names[id(t)], m, t.udim, ext)))
                for t in sel for m in maps]
        src = {os.path.normcase(os.path.abspath(t.path)) for t in self.tiles}
        if any(os.path.normcase(os.path.abspath(p)) in src for _, _, p in jobs):
            QtWidgets.QMessageBox.critical(self, APP_NAME, "The output name would overwrite the input files.")
            return
        existing = [p for _, _, p in jobs if os.path.exists(p)]
        if existing:
            r = QtWidgets.QMessageBox.question(
                self, APP_NAME, f"{len(existing)} file(s) already exist in the output folder. Overwrite?")
            if r != QtWidgets.QMessageBox.Yes:
                return
        try:
            os.makedirs(outdir, exist_ok=True)
        except OSError as e:
            QtWidgets.QMessageBox.critical(self, APP_NAME, f"Cannot create the output folder:\n{outdir}\n\n{e}")
            return

        s, lo, hi = self.settings(), self.lo, self.hi
        tiles = sel

        def job(progress):
            R = max(hi - lo, 1e-8)
            written, errors = 0, []
            for i, t in enumerate(tiles):
                progress(i, len(tiles), f"Exporting {t.label}")
                try:
                    h = read_height(t.path)
                    out = {}
                    single = [m for m in maps if m != "packed"]
                    if single:
                        d = raw_detail(h, s, 1.0) * (s.intensity / R)
                        out = maps_from_detail(d, s, single)
                    if "packed" in maps:
                        out["packed"] = packed_from_height(h, s, 1.0, lo, hi, pack, slots)
                    if target and max(h.shape) > target:
                        f = target / max(h.shape)
                        size = (max(1, round(h.shape[1] * f)), max(1, round(h.shape[0] * f)))
                        out = {k: cv2.resize(v, size, interpolation=cv2.INTER_AREA) for k, v in out.items()}
                    for m in maps:
                        name = build_output_name(tpl, names[id(t)], m, t.udim, ext)
                        write_map(os.path.join(outdir, name), out[m], kind)
                        written += 1
                except Exception as e:
                    errors.append(f"{t.label}: {e}")
            progress(len(tiles), len(tiles), "")
            return written, errors

        self._exporting = True
        self.b_export.setEnabled(False)
        self.exp_bar.setVisible(True)
        self.exp_bar.setRange(0, len(tiles))
        self.exp_bar.setValue(0)

        def prog(i, n, msg):
            self.exp_bar.setValue(i)
            if msg:
                self.status.showMessage(msg)

        def finish(res=None, msg=None):
            self._exporting = False
            self.b_export.setEnabled(True)
            self.exp_bar.setVisible(False)
            if msg:
                QtWidgets.QMessageBox.critical(self, APP_NAME, msg)
                return
            written, errors = res
            text = f"Exported {written} file(s) to\n{outdir}"
            if errors:
                text += "\n\nErrors:\n" + "\n".join(errors)
                QtWidgets.QMessageBox.warning(self, APP_NAME, text)
            else:
                self.status.showMessage(text.replace("\n", " "))
                QtWidgets.QMessageBox.information(self, APP_NAME, text)

        self.run(job, done=lambda r: finish(r), error=lambda m: finish(msg=m), progress=prog)


# ------------------------------------------------------------------- theme
# Matches riccardocolombo.xyz: warm near-black, cream text, copper accent,
# Bebas Neue titles, Karla body, pill buttons.
THEME = {
    "bg": "#151513",
    "panel": "#181816",
    "view": "#0e0e0d",
    "field": "#1f1e1b",
    "border": "#2d2b27",
    "border_hi": "#4a4640",
    "text": "#ebe5d9",
    "muted": "#8e887d",
    "accent": "#c97b52",
    "accent_fill": "#3b281d",
}
FONTS = {"title": "Bebas Neue", "body": "Karla"}


def resource_dir():
    return getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))


def load_fonts():
    fdir = os.path.join(resource_dir(), "fonts")
    for key, fn in (("title", "BebasNeue-Regular.ttf"), ("body", "Karla.ttf")):
        fid = QtGui.QFontDatabase.addApplicationFont(os.path.join(fdir, fn))
        fams = QtGui.QFontDatabase.applicationFontFamilies(fid) if fid >= 0 else []
        if fams:
            FONTS[key] = fams[0]
        elif key == "title":
            FONTS[key] = "Impact"
        else:
            FONTS[key] = "Segoe UI"


def make_section(title, form=False):
    w = QtWidgets.QWidget()
    w.setObjectName("Section")
    v = QtWidgets.QVBoxLayout(w)
    v.setContentsMargins(0, 0, 0, 0)
    v.setSpacing(10)
    t = QtWidgets.QLabel(title.upper())
    t.setObjectName("SectionTitle")
    f = QtGui.QFont(FONTS["body"], 9)
    f.setWeight(QtGui.QFont.DemiBold)
    f.setLetterSpacing(QtGui.QFont.AbsoluteSpacing, 2.4)
    t.setFont(f)
    line = QtWidgets.QFrame()
    line.setObjectName("SectionLine")
    line.setFixedHeight(1)
    v.addWidget(line)
    v.addWidget(t)
    if form:
        lay = QtWidgets.QFormLayout()
        lay.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        lay.setHorizontalSpacing(14)
        lay.setVerticalSpacing(10)
    else:
        lay = QtWidgets.QVBoxLayout()
        lay.setSpacing(8)
    v.addLayout(lay)
    return w, lay


def apply_theme(app):
    load_fonts()
    app.setStyle("Fusion")
    T = THEME
    pal = QtGui.QPalette()
    for role, c in ((QtGui.QPalette.Window, T["bg"]), (QtGui.QPalette.WindowText, T["text"]),
                    (QtGui.QPalette.Base, T["field"]), (QtGui.QPalette.AlternateBase, T["panel"]),
                    (QtGui.QPalette.Text, T["text"]), (QtGui.QPalette.Button, T["field"]),
                    (QtGui.QPalette.ButtonText, T["text"]), (QtGui.QPalette.Highlight, T["accent"]),
                    (QtGui.QPalette.HighlightedText, "#111111"), (QtGui.QPalette.ToolTipBase, T["field"]),
                    (QtGui.QPalette.ToolTipText, T["text"]), (QtGui.QPalette.PlaceholderText, T["muted"])):
        pal.setColor(role, QtGui.QColor(c))
    app.setPalette(pal)
    f = QtGui.QFont(FONTS["body"], 10)
    app.setFont(f)
    import tempfile
    arrow = os.path.join(tempfile.gettempdir(), "curvex_arrow.svg")
    try:
        with open(arrow, "w") as fh:
            fh.write('<svg xmlns="http://www.w3.org/2000/svg" width="10" height="6" viewBox="0 0 10 6">'
                     f'<path d="M1 1l4 4 4-4" fill="none" stroke="{T["muted"]}" stroke-width="1.5"/></svg>')
    except OSError:
        pass
    arrow = arrow.replace("\\", "/")
    app.setStyleSheet(f"""
    QMainWindow, QWidget#Panel {{ background: {T['panel']}; }}
    QScrollArea#PanelScroll {{ background: {T['panel']}; border: none;
        border-right: 1px solid {T['border']}; }}
    QSplitter::handle {{ background: {T['border']}; }}
    QLabel {{ color: {T['text']}; }}
    QLabel#AppTitle {{ font-family: "{FONTS['title']}"; font-size: 44px; color: {T['text']};
        padding: 0; margin: 0; }}
    QLabel#AppSub {{ color: {T['muted']}; font-size: 11px; letter-spacing: 2px; }}
    QLabel#SectionTitle {{ color: {T['accent']}; padding-top: 2px; }}
    QFrame#SectionLine {{ background: {T['border']}; border: none; }}
    QWidget#Section QLabel {{ color: {T['muted']}; }}
    QWidget#Section QLabel#SectionTitle {{ color: {T['accent']}; }}
    QWidget#Section QLabel#Info {{ color: {T['text']}; }}
    QWidget#Section QLabel#Hint {{ color: {T['muted']}; font-size: 11px; }}
    QWidget#Section QLabel#SlotInfo {{ font-size: 11px; font-weight: 700; letter-spacing: 1px;
        color: {T['text']}; background: {T['field']}; border: 1px solid {T['border_hi']};
        border-radius: 10px; padding: 3px 9px; }}
    QWidget#Section QLabel#SlotInfo[custom="true"] {{ color: {T['text']}; font-weight: 400; letter-spacing: 0px;
        background: {T['accent_fill']}; border-color: {T['accent']}; }}
    QWidget#ViewBar {{ background: {T['bg']}; border-bottom: 1px solid {T['border']}; }}
    QFrame#ViewSep {{ background: {T['border_hi']}; }}
    QLabel#ViewLabel {{ color: {T['muted']}; padding-right: 4px; }}
    QPushButton#Seg {{ border-radius: 14px; padding: 5px 10px; min-height: 16px; border-color: {T['border']}; }}
    QPushButton#Seg:checked {{ background: {T['accent_fill']}; border-color: {T['accent']}; }}
    QFrame#IsoPanel {{ background: rgba(21, 21, 19, 225); border: 1px solid {T['border_hi']}; border-radius: 12px; }}
    QPushButton#Iso {{ border-radius: 11px; padding: 4px 0px; min-height: 14px; min-width: 46px; border-color: {T['border']};
        background: {T['field']}; }}
    QPushButton#Iso:checked {{ background: {T['accent_fill']}; border-color: {T['accent']}; }}
    QPushButton#Nav {{ border-radius: 14px; padding: 4px 9px; min-height: 16px; min-width: 12px; border-color: {T['border']}; }}
    QWidget#Section QLabel#ExportSummary {{ color: {T['text']}; font-size: 14px; padding: 8px 10px;
        background: {T['field']}; border: 1px solid {T['border']}; border-radius: 6px; }}

    QPushButton {{ background: transparent; color: {T['text']}; border: 1px solid {T['border_hi']};
        border-radius: 17px; padding: 7px 18px; min-height: 20px; }}
    QPushButton:hover {{ border-color: {T['text']}; }}
    QPushButton:pressed {{ background: {T['field']}; }}
    QPushButton:disabled {{ color: {T['border_hi']}; border-color: {T['border']}; }}
    QPushButton#Small {{ padding: 4px 12px; border-radius: 14px; min-height: 18px; }}
    QPushButton#Toggle {{ padding: 6px 14px; }}
    QPushButton#Toggle:checked {{ background: {T['accent_fill']}; border-color: {T['accent']}; }}
    QPushButton#Primary {{ background: {T['accent_fill']}; border: 1px solid {T['accent']};
        border-radius: 20px; font-weight: 700; letter-spacing: 2px; }}
    QPushButton#Primary:hover {{ background: #4a3224; }}
    QPushButton#Primary:disabled {{ color: {T['muted']}; border-color: {T['border_hi']};
        background: transparent; }}

    QDoubleSpinBox, QLineEdit, QComboBox {{ background: {T['field']}; color: {T['text']};
        border: 1px solid {T['border']}; border-radius: 6px; padding: 5px 8px;
        selection-background-color: {T['accent']}; selection-color: #111; }}
    QDoubleSpinBox:focus, QLineEdit:focus, QComboBox:focus {{ border-color: {T['accent']}; }}
    QComboBox::drop-down {{ border: none; width: 22px; }}
    QComboBox::down-arrow {{ image: url("{arrow}"); width: 10px; height: 6px; margin-right: 10px; }}
    QComboBox QAbstractItemView {{ background: {T['field']}; color: {T['text']};
        border: 1px solid {T['border_hi']}; selection-background-color: {T['accent_fill']};
        selection-color: {T['text']}; outline: none; }}

    QSlider::groove:horizontal {{ height: 2px; background: {T['border_hi']}; border-radius: 1px; }}
    QSlider::sub-page:horizontal {{ background: {T['accent']}; border-radius: 1px; }}
    QSlider::handle:horizontal {{ background: {T['text']}; width: 12px; height: 12px;
        margin: -5px 0; border-radius: 6px; }}
    QSlider::handle:horizontal:hover {{ background: #ffffff; }}

    QCheckBox {{ color: {T['text']}; spacing: 8px; }}
    QCheckBox::indicator {{ width: 13px; height: 13px; border: 1px solid {T['border_hi']};
        border-radius: 3px; background: {T['field']}; }}
    QCheckBox::indicator:checked {{ background: {T['accent']}; border-color: {T['accent']}; }}

    QProgressBar {{ background: {T['field']}; border: none; border-radius: 2px; height: 4px;
        max-height: 4px; color: transparent; }}
    QProgressBar::chunk {{ background: {T['accent']}; border-radius: 2px; }}

    QStatusBar {{ background: {T['bg']}; color: {T['muted']}; border-top: 1px solid {T['border']};
        font-size: 11px; }}
    QStatusBar QLabel {{ color: {T['muted']}; font-size: 11px; padding-right: 10px; }}
    QToolTip {{ background: {T['field']}; color: {T['text']}; border: 1px solid {T['border_hi']};
        padding: 4px 6px; }}
    QScrollBar:vertical {{ background: transparent; width: 8px; margin: 0; }}
    QScrollBar::handle:vertical {{ background: {T['border_hi']}; border-radius: 4px; min-height: 30px; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
    QMessageBox {{ background: {T['panel']}; }}
    """)

def main():
    if sys.platform == "win32":  # own taskbar icon instead of the Python one
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Curvex.Curvex")
        except Exception:
            pass
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setWindowIcon(QtGui.QIcon(os.path.join(resource_dir(), "assets", "curvex_icon.png")))
    apply_theme(app)
    w = MainWindow()
    w.show()
    args = [a for a in sys.argv[1:] if os.path.exists(a)]
    if args:
        QtCore.QTimer.singleShot(0, lambda: w.load(args))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
