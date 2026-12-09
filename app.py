#!/usr/bin/env python3
"""Auto Cropper - review, crop and enhance batches of bird photographs."""
import copy
import sys
from collections import OrderedDict
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal, QRectF, QPointF, QSettings, QTimer, QSize
from PySide6.QtGui import QImage, QPainter, QColor, QPen, QPainterPath, QKeySequence, QShortcut, QPixmap, QIcon, QBrush
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QGroupBox, QLabel, QPushButton,
    QListWidget, QListWidgetItem, QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox, QCheckBox,
    QFileDialog, QMessageBox, QProgressDialog, QAbstractItemView, QScrollArea)

import core


def pil_to_qimage(im):
    im = im.convert("RGB")
    data = im.tobytes("raw", "RGB")
    return QImage(data, im.width, im.height, im.width * 3, QImage.Format_RGB888).copy()


# ---------------------------------------------------------------------------
# Background workers (keep the GUI responsive)
# ---------------------------------------------------------------------------
class ImportWorker(QThread):
    progress = Signal(int, int)

    def __init__(self, folder, saved):
        super().__init__()
        self.folder, self.saved = folder, saved
        self.items, self.thumbs, self.skipped = [], [], []
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        paths = core.scan_folder(self.folder)
        for i, p in enumerate(paths):
            if self._cancel:
                return
            self.progress.emit(i, len(paths))
            try:
                prev, size = core.load_preview(p)
                saved = self.saved.get(str(p))
                if saved:
                    item = core.ImageItem.from_dict(saved)
                    item.size = list(size)
                else:
                    item = core.analyse(p, prev, size)
                t = prev.copy()
                t.thumbnail((96, 96))
                self.items.append(item)
                self.thumbs.append(pil_to_qimage(t))
            except Exception as e:  # noqa: BLE001 - skip bad files, keep going
                self.skipped.append(f"{p.name}: {e}")
        self.progress.emit(len(paths), len(paths))


class ExportWorker(QThread):
    progress = Signal(int, int)

    def __init__(self, items, out_dir, quality):
        super().__init__()
        self.items, self.out_dir, self.quality = items, out_dir, quality
        self.results = []

    def run(self):
        for i, it in enumerate(self.items):
            self.progress.emit(i, len(self.items))
            try:
                self.results.append((it.name, True, str(core.export_item(it, self.out_dir, self.quality))))
            except Exception as e:  # noqa: BLE001
                self.results.append((it.name, False, f"{type(e).__name__}: {e}"))
        self.progress.emit(len(self.items), len(self.items))


# ---------------------------------------------------------------------------
# Image canvas with interactive crop box
# ---------------------------------------------------------------------------
# handle -> (moves left edge, right edge, top edge, bottom edge)
HANDLES = {"tl": (1, 0, 1, 0), "t": (0, 0, 1, 0), "tr": (0, 1, 1, 0), "r": (0, 1, 0, 0),
           "br": (0, 1, 0, 1), "b": (0, 0, 0, 1), "bl": (1, 0, 0, 1), "l": (1, 0, 0, 0)}
CURSORS = {"tl": Qt.SizeFDiagCursor, "br": Qt.SizeFDiagCursor, "tr": Qt.SizeBDiagCursor,
           "bl": Qt.SizeBDiagCursor, "t": Qt.SizeVerCursor, "b": Qt.SizeVerCursor,
           "l": Qt.SizeHorCursor, "r": Qt.SizeHorCursor, "move": Qt.SizeAllCursor, "new": Qt.CrossCursor}


class Canvas(QWidget):
    cropChanged = Signal()

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(400, 300)
        self.img = self.orig = None
        self.W = self.H = 1
        self.crop = [0, 0, 1, 1]
        self.zoom, self.pan = 1.0, QPointF(0, 0)
        self.show_original = self.crop_preview = False
        self.aspect = None  # None = free, "orig" = image ratio, or a float (w/h)
        self.drag = None

    # -- state -------------------------------------------------------------
    def set_image(self, adjusted, original, W, H, crop, reset_view=True):
        self.img, self.orig, self.W, self.H = adjusted, original, max(W, 1), max(H, 1)
        self.crop = list(crop)
        if reset_view:
            self.zoom, self.pan = 1.0, QPointF(0, 0)
        self.update()

    def set_crop(self, crop):
        self.crop = list(crop)
        self.update()

    def set_zoom_100(self):
        fit = min(self.width() / self.W, self.height() / self.H)
        self.zoom, self.pan = 1.0 / fit, QPointF(0, 0)
        self.update()

    def fit_view(self):
        self.zoom, self.pan = 1.0, QPointF(0, 0)
        self.update()

    # -- geometry ----------------------------------------------------------
    def _scale(self):
        return min(self.width() / self.W, self.height() / self.H) * self.zoom

    def _base(self, s):
        return QPointF((self.width() - self.W * s) / 2, (self.height() - self.H * s) / 2)

    def _origin(self):
        s = self._scale()
        return self._base(s) + self.pan

    def to_widget(self, x, y):
        o, s = self._origin(), self._scale()
        return QPointF(o.x() + x * s, o.y() + y * s)

    def to_image(self, p):
        o, s = self._origin(), self._scale()
        return (p.x() - o.x()) / s, (p.y() - o.y()) / s

    def _crop_rect(self):
        x, y, w, h = self.crop
        a, b = self.to_widget(x, y), self.to_widget(x + w, y + h)
        return QRectF(a, b)

    def _handle_points(self, r):
        xm, ym = r.center().x(), r.center().y()
        return {"tl": r.topLeft(), "t": QPointF(xm, r.top()), "tr": r.topRight(), "r": QPointF(r.right(), ym),
                "br": r.bottomRight(), "b": QPointF(xm, r.bottom()), "bl": r.bottomLeft(), "l": QPointF(r.left(), ym)}

    def _hit(self, pos):
        r = self._crop_rect()
        for name, pt in self._handle_points(r).items():
            if abs(pos.x() - pt.x()) <= 8 and abs(pos.y() - pt.y()) <= 8:
                return name
        return "move" if r.contains(pos) else "new"

    def _min(self):
        return min(16.0, self.W, self.H)

    # -- painting ----------------------------------------------------------
    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(24, 24, 24))
        if self.img is None:
            p.setPen(QColor(150, 150, 150))
            p.drawText(self.rect(), Qt.AlignCenter, "Open a folder of images (Ctrl+O)")
            return
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        img = self.orig if (self.show_original and self.orig is not None) else self.img
        fx, fy = img.width() / self.W, img.height() / self.H
        if self.crop_preview:
            x, y, w, h = self.crop
            s = min(self.width() / w, self.height() / h) * 0.98
            target = QRectF((self.width() - w * s) / 2, (self.height() - h * s) / 2, w * s, h * s)
            p.drawImage(target, img, QRectF(x * fx, y * fy, w * fx, h * fy))
        else:
            o, s = self._origin(), self._scale()
            target = QRectF(o.x(), o.y(), self.W * s, self.H * s)
            p.drawImage(target, img)
            r = self._crop_rect()
            dim = QPainterPath()
            dim.addRect(target)
            dim.addRect(r)
            dim.setFillRule(Qt.OddEvenFill)
            p.fillPath(dim, QColor(0, 0, 0, 150))
            p.setPen(QPen(QColor(255, 255, 255, 70), 1))
            for k in (1, 2):
                p.drawLine(QPointF(r.left() + r.width() * k / 3, r.top()), QPointF(r.left() + r.width() * k / 3, r.bottom()))
                p.drawLine(QPointF(r.left(), r.top() + r.height() * k / 3), QPointF(r.right(), r.top() + r.height() * k / 3))
            p.setPen(QPen(QColor(255, 220, 60), 2))
            p.setBrush(Qt.NoBrush)
            p.drawRect(r)
            p.setPen(QPen(QColor(20, 20, 20), 1))
            p.setBrush(QColor(255, 220, 60))
            for pt in self._handle_points(r).values():
                p.drawRect(QRectF(pt.x() - 4, pt.y() - 4, 8, 8))
            p.setPen(QColor(255, 220, 60))
            p.drawText(QPointF(r.left() + 4, r.top() - 6), f"{self.crop[2]:.0f} x {self.crop[3]:.0f} px")
        if self.show_original:
            p.setPen(QColor(255, 255, 255))
            p.drawText(12, 22, "ORIGINAL (hold Space)")

    # -- mouse / keys ------------------------------------------------------
    def mousePressEvent(self, e):
        self.setFocus()
        if self.img is None:
            return
        if e.button() == Qt.LeftButton and not self.crop_preview:
            self.drag = (self._hit(e.position()), e.position(), list(self.crop), None)
        elif e.button() in (Qt.RightButton, Qt.MiddleButton):
            self.drag = ("pan", e.position(), None, QPointF(self.pan))

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self.drag is None:
            if self.img is not None and not self.crop_preview:
                self.setCursor(CURSORS[self._hit(pos)])
            return
        kind, start, c0, pan0 = self.drag
        if kind == "pan":
            self.pan = pan0 + (pos - start)
            self.update()
            return
        s, W, H, mn = self._scale(), self.W, self.H, self._min()
        clamp = lambda v, lo, hi: max(lo, min(hi, v))
        dx, dy = (pos.x() - start.x()) / s, (pos.y() - start.y()) / s
        if kind == "move":
            self.crop = [clamp(c0[0] + dx, 0, W - c0[2]), clamp(c0[1] + dy, 0, H - c0[3]), c0[2], c0[3]]
        elif kind == "new":
            if (pos - start).manhattanLength() < 6:
                return
            lock = self._lock_ratio(e, c0)
            if lock:
                self.crop = self._new_locked(start, pos, lock)
                self.update()
                self.cropChanged.emit()
                return
            ax, ay = self.to_image(start)
            bx, by = self.to_image(pos)
            x0, x1 = sorted((clamp(ax, 0, W), clamp(bx, 0, W)))
            y0, y1 = sorted((clamp(ay, 0, H), clamp(by, 0, H)))
            x1, y1 = max(x1, min(x0 + mn, W)), max(y1, min(y0 + mn, H))
            self.crop = [x0, y0, x1 - x0, y1 - y0]
        else:
            lock = self._lock_ratio(e, c0)
            if lock:
                self.crop = self._resize_locked(kind, c0, dx, dy, lock)
                self.update()
                self.cropChanged.emit()
                return
            l, r, t, b = HANDLES[kind]
            x0, y0, x1, y1 = c0[0], c0[1], c0[0] + c0[2], c0[1] + c0[3]
            if l: x0 = clamp(x0 + dx, 0, x1 - mn)
            if r: x1 = clamp(x1 + dx, x0 + mn, W)
            if t: y0 = clamp(y0 + dy, 0, y1 - mn)
            if b: y1 = clamp(y1 + dy, y0 + mn, H)
            self.crop = [x0, y0, x1 - x0, y1 - y0]
        self.update()
        self.cropChanged.emit()

    # -- aspect ratio ------------------------------------------------------
    def ratio(self):
        return self.W / self.H if self.aspect == "orig" else self.aspect

    def _lock_ratio(self, e, c0):
        """Ratio to keep while dragging: the preset, or (Shift) the ratio at drag start."""
        r = self.ratio()
        if r:
            return r
        if e.modifiers() & Qt.ShiftModifier and c0[3] > 0:
            return c0[2] / c0[3]
        return None

    def set_aspect(self, mode):
        """Select a preset (None, "orig" or w/h float) and fit the crop to it."""
        self.aspect = mode
        r = self.ratio()
        if r and self.img is not None:
            x, y, w, h = self.crop
            nw, nh = (h * r, h) if w / h > r else (w, w / r)
            cx, cy = x + w / 2, y + h / 2
            self.crop = [max(0, min(cx - nw / 2, self.W - nw)), max(0, min(cy - nh / 2, self.H - nh)), nw, nh]
            self.cropChanged.emit()
        self.update()

    def _resize_locked(self, kind, c0, dx, dy, ratio):
        """Resize via handle `kind` keeping w/h == ratio, inside the image.
        Corners are anchored at the opposite corner; edges grow about the centre of the other axis."""
        l, r, t, b = HANDLES[kind]
        W, H = self.W, self.H
        x0, y0, w0, h0 = c0
        cx, cy = x0 + w0 / 2, y0 + h0 / 2
        ax = x0 + w0 if l else x0   # fixed x edge (unused for top/bottom handles)
        ay = y0 + h0 if t else y0   # fixed y edge (unused for left/right handles)
        if (l or r) and (t or b):
            w = max(w0 + (dx if r else -dx), (h0 + (dy if b else -dy)) * ratio)
            wmax = min(W - ax if r else ax, (H - ay if b else ay) * ratio)
        elif l or r:
            w = w0 + (dx if r else -dx)
            wmax = min(W - ax if r else ax, 2 * min(cy, H - cy) * ratio)
        else:
            w = (h0 + (dy if b else -dy)) * ratio
            wmax = min((H - ay if b else ay) * ratio, 2 * min(cx, W - cx))
        mn = self._min()
        w = max(min(w, wmax), min(max(mn, mn * ratio), wmax))
        h = w / ratio
        x = cx - w / 2 if not (l or r) else (ax if r else ax - w)
        y = cy - h / 2 if not (t or b) else (ay if b else ay - h)
        return [x, y, w, h]

    def _new_locked(self, start, pos, ratio):
        """Draw a fresh box from `start` to `pos` with a fixed ratio."""
        ax, ay = (max(0, min(v, m)) for v, m in zip(self.to_image(start), (self.W, self.H)))
        bx, by = self.to_image(pos)
        sx, sy = (1 if bx >= ax else -1), (1 if by >= ay else -1)
        w = max(abs(bx - ax), abs(by - ay) * ratio)
        wmax = min(self.W - ax if sx > 0 else ax, (self.H - ay if sy > 0 else ay) * ratio)
        mn = self._min()
        w = max(min(w, wmax), min(max(mn, mn * ratio), wmax))
        h = w / ratio
        return [ax if sx > 0 else ax - w, ay if sy > 0 else ay - h, w, h]

    def mouseReleaseEvent(self, _):
        self.drag = None

    def wheelEvent(self, e):
        if self.img is None:
            return
        steps = e.angleDelta().y() / 120.0
        if e.modifiers() & Qt.ControlModifier:  # zoom the view about the cursor
            pos = e.position()
            ix, iy = self.to_image(pos)
            self.zoom = max(0.25, min(40.0, self.zoom * 1.2 ** steps))
            s = self._scale()
            self.pan = QPointF(pos.x() - ix * s, pos.y() - iy * s) - self._base(s)
        else:  # scroll = grow/shrink the crop about its centre, keeping its shape
            x, y, w, h = self.crop
            f = min(0.9 ** steps, self.W / w, self.H / h)
            f = max(f, self._min() / min(w, h))
            nw, nh = w * f, h * f
            cx, cy = x + w / 2, y + h / 2
            self.crop = [max(0, min(cx - nw / 2, self.W - nw)), max(0, min(cy - nh / 2, self.H - nh)), nw, nh]
            self.cropChanged.emit()
        self.update()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Space and not e.isAutoRepeat():
            self.show_original = True
            self.update()
        else:
            super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key_Space and not e.isAutoRepeat():
            self.show_original = False
            self.update()
        else:
            super().keyReleaseEvent(e)


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------
ASPECT_PRESETS = [("Free", None), ("Same as image", "orig"), ("1:1", 1.0), ("2:3 portrait", 2 / 3), ("3:2 landscape", 3 / 2),
                  ("3:4 portrait", 3 / 4), ("4:3 landscape", 4 / 3), ("4:5 portrait", 4 / 5), ("5:4 landscape", 5 / 4),
                  ("9:16 portrait", 9 / 16), ("16:9 landscape", 16 / 9)]
STATUS_STYLE = {"accepted": ("ACCEPTED", "#2e7d32"), "rejected": ("REJECTED", "#c62828"),
                "unreviewed": ("UNREVIEWED", "#555555")}
STATUS_SYMBOL = {"accepted": "\u2713", "rejected": "\u2717", "unreviewed": "\u00b7"}


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Auto Cropper")
        self.resize(1500, 900)
        self.settings = QSettings("autocropper", "autocropper")
        self.folder, self.items, self.idx = None, [], -1
        self.previews = OrderedDict()
        self.cur_pil = self.cur_q0 = None
        self.locations = core.load_locations()
        self._save_timer = QTimer(self, singleShot=True, interval=1000)
        self._save_timer.timeout.connect(self.save_session)
        self._import = self._export = None
        self._build_ui()
        self._build_shortcuts()
        self.statusBar().showMessage("Open a folder of images to begin (Ctrl+O).")

    # -- UI construction ---------------------------------------------------
    def _btn(self, text, slot, tip=None):
        b = QPushButton(text)
        b.clicked.connect(slot)
        b.setFocusPolicy(Qt.NoFocus)  # keep keyboard focus on the canvas
        if tip:
            b.setToolTip(tip)
        return b

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        lay = QHBoxLayout(root)

        self.list = QListWidget()
        self.list.setIconSize(QSize(72, 72))
        self.list.setFixedWidth(210)
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list.setFocusPolicy(Qt.NoFocus)
        self.list.currentRowChanged.connect(lambda r: r >= 0 and r != self.idx and self.goto(r))
        lay.addWidget(self.list)

        mid = QVBoxLayout()
        self.canvas = Canvas()
        self.canvas.cropChanged.connect(self._crop_changed)
        mid.addWidget(self.canvas, 1)
        self.status_lbl = QLabel("UNREVIEWED")
        self.status_lbl.setAlignment(Qt.AlignCenter)
        self.progress_lbl = QLabel("")
        bar = QHBoxLayout()
        bar.addWidget(self._btn("\u25c0 Previous (\u2190)", lambda: self.step(-1)))
        bar.addWidget(self._btn("Reject (R)", self.reject))
        bar.addWidget(self.status_lbl, 1)
        bar.addWidget(self._btn("Accept (E)", self.accept))
        bar.addWidget(self._btn("Next (Q / \u2192) \u25b6", lambda: self.step(1)))
        mid.addLayout(bar)
        mid.addWidget(self.progress_lbl)
        lay.addLayout(mid, 1)

        side = QWidget()
        sl = QVBoxLayout(side)
        sl.addWidget(self._btn("Open folder\u2026 (Ctrl+O)", self.open_folder))

        g = QGroupBox("Exposure / contrast")
        gl = QVBoxLayout(g)
        self.ev_lbl, self.con_lbl = QLabel(), QLabel()
        gl.addWidget(self.ev_lbl)
        r = QHBoxLayout()
        r.addWidget(self._btn("\u2212 (S)", lambda: self.bump("exposure", -1)))
        r.addWidget(self._btn("+ (W)", lambda: self.bump("exposure", 1)))
        gl.addLayout(r)
        gl.addWidget(self.con_lbl)
        r = QHBoxLayout()
        r.addWidget(self._btn("\u2212 (A)", lambda: self.bump("contrast", -1)))
        r.addWidget(self._btn("+ (D)", lambda: self.bump("contrast", 1)))
        gl.addLayout(r)
        self.ev_step = QDoubleSpinBox(); self.ev_step.setRange(0.01, 1); self.ev_step.setSingleStep(0.05)
        self.ev_step.setValue(float(self.settings.value("ev_step", 0.1)))
        self.con_step = QDoubleSpinBox(); self.con_step.setRange(0.01, 0.5); self.con_step.setSingleStep(0.01)
        self.con_step.setValue(float(self.settings.value("con_step", 0.05)))
        r = QHBoxLayout()
        r.addWidget(QLabel("Step EV")); r.addWidget(self.ev_step)
        r.addWidget(QLabel("Step con.")); r.addWidget(self.con_step)
        gl.addLayout(r)
        r = QHBoxLayout()
        r.addWidget(self._btn("Reset to auto", lambda: self.reset_adjust(True)))
        r.addWidget(self._btn("Reset to zero", lambda: self.reset_adjust(False)))
        gl.addLayout(r)
        sl.addWidget(g)

        g = QGroupBox("Crop / view")
        gl = QVBoxLayout(g)
        self.crop_lbl = QLabel()
        gl.addWidget(self.crop_lbl)
        gl.addWidget(QLabel("Drag box / handles; drag outside to draw a new box.\nHold Shift while resizing to keep the aspect ratio.\nScroll = resize crop, Ctrl+scroll = zoom,\nright-drag = pan, hold Space = original."))
        self.aspect_combo = QComboBox()
        self.aspect_combo.setFocusPolicy(Qt.NoFocus)
        for label, data in ASPECT_PRESETS:
            self.aspect_combo.addItem(label, data)
        self.aspect_combo.currentIndexChanged.connect(lambda i: self.canvas.set_aspect(self.aspect_combo.itemData(i)))
        r = QHBoxLayout()
        r.addWidget(QLabel("Aspect"))
        r.addWidget(self.aspect_combo, 1)
        r.addWidget(self._btn("\u21c4 Swap", self.swap_aspect, "Switch between portrait and landscape (e.g. 2:3 \u2194 3:2)"))
        gl.addLayout(r)
        r = QHBoxLayout()
        r.addWidget(self._btn("Crop: auto", lambda: self.reset_crop(True)))
        r.addWidget(self._btn("Crop: full image", lambda: self.reset_crop(False)))
        gl.addLayout(r)
        r = QHBoxLayout()
        r.addWidget(self._btn("Fit", self.canvas.fit_view))
        r.addWidget(self._btn("100%", self.canvas.set_zoom_100))
        gl.addLayout(r)
        self.prev_chk = QCheckBox("Preview cropped result (V)")
        self.prev_chk.setFocusPolicy(Qt.NoFocus)
        self.prev_chk.toggled.connect(self._toggle_preview)
        gl.addWidget(self.prev_chk)
        sl.addWidget(g)

        g = QGroupBox("Location metadata")
        gl = QVBoxLayout(g)
        self.loc_combo = QComboBox()
        self.loc_combo.activated.connect(self._pick_location)
        gl.addWidget(self.loc_combo)
        self.name_edit, self.lat_edit, self.lon_edit = QLineEdit(), QLineEdit(), QLineEdit()
        self.name_edit.setPlaceholderText("Location name")
        self.lat_edit.setPlaceholderText("Latitude (any precision)")
        self.lon_edit.setPlaceholderText("Longitude (any precision)")
        self.lat_edit.setToolTip("Leave empty to keep the photo's existing GPS data.")
        for e in (self.name_edit, self.lat_edit, self.lon_edit):
            e.editingFinished.connect(self._commit_meta)
            gl.addWidget(e)
        r = QHBoxLayout()
        r.addWidget(self._btn("Save new", self.loc_save_new))
        r.addWidget(self._btn("Update", self.loc_update))
        r.addWidget(self._btn("Delete", self.loc_delete))
        gl.addLayout(r)
        gl.addWidget(self._btn("Apply to selected thumbnails", self.apply_to_selected,
                               "Ctrl/Shift-click thumbnails, then copy this image's location to them."))
        sl.addWidget(g)

        g = QGroupBox("Export accepted images")
        gl = QVBoxLayout(g)
        r = QHBoxLayout()
        self.out_edit = QLineEdit(self.settings.value("out_dir", ""))
        self.out_edit.setPlaceholderText("Output folder")
        r.addWidget(self.out_edit)
        r.addWidget(self._btn("\u2026", self.browse_out))
        gl.addLayout(r)
        r = QHBoxLayout()
        r.addWidget(QLabel("JPEG/WebP quality"))
        self.quality = QSpinBox(); self.quality.setRange(1, 100)
        self.quality.setValue(int(self.settings.value("quality", 92)))
        r.addWidget(self.quality)
        gl.addLayout(r)
        gl.addWidget(QLabel("RAW files are developed and exported as JPEG."))
        gl.addWidget(self._btn("Export", self.export))
        sl.addWidget(g)
        sl.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(330)
        lay.addWidget(scroll)
        self._refresh_loc_combo()

    def _build_shortcuts(self):
        def sc(key, fn):
            QShortcut(QKeySequence(key), self, activated=fn)
        sc("Ctrl+O", self.open_folder)
        sc("Q", lambda: self.step(1)); sc("Right", lambda: self.step(1)); sc("Left", lambda: self.step(-1))
        sc("E", self.accept); sc("R", self.reject)
        sc("W", lambda: self.bump("exposure", 1)); sc("S", lambda: self.bump("exposure", -1))
        sc("D", lambda: self.bump("contrast", 1)); sc("A", lambda: self.bump("contrast", -1))
        sc("V", lambda: self.prev_chk.toggle())

    # -- import ------------------------------------------------------------
    def open_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Choose a folder of images", self.settings.value("last_dir", ""))
        if d:
            self.start_import(d)

    def start_import(self, folder):
        self.save_session()
        self.settings.setValue("last_dir", folder)
        saved, index = core.load_session(folder)
        w = ImportWorker(folder, saved)
        dlg = QProgressDialog("Importing and analysing images\u2026", "Cancel", 0, 1, self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        w.progress.connect(lambda i, n: (dlg.setMaximum(max(n, 1)), dlg.setValue(i)))
        dlg.canceled.connect(w.cancel)
        w.finished.connect(lambda: self._import_done(w, dlg, folder, index))
        self._import = w
        w.start()

    def _import_done(self, w, dlg, folder, index):
        cancelled = w._cancel  # read first: closing the dialog itself emits "canceled"
        dlg.canceled.disconnect()
        dlg.close()
        if cancelled:
            self.statusBar().showMessage("Import cancelled.")
            return
        self.folder, self.items, self.previews = folder, w.items, OrderedDict()
        self.list.blockSignals(True)
        self.list.clear()
        for it, th in zip(w.items, w.thumbs):
            li = QListWidgetItem(QIcon(QPixmap.fromImage(th)), it.name)
            self.list.addItem(li)
        self.list.blockSignals(False)
        for i in range(len(self.items)):
            self._row(i)
        if not self.out_edit.text():
            self.out_edit.setText(str(Path(folder) / "cropped"))
        msg = f"Loaded {len(self.items)} image(s) from {folder}"
        notes = []
        if w.skipped:
            notes.append(f"Skipped {len(w.skipped)} unreadable file(s):\n" + "\n".join(w.skipped[:8]))
        if core.detector_error():
            notes.append("Bird detection is unavailable, so crops default to the full frame.\n"
                         "Install it with:  pip install ultralytics\n(" + core.detector_error() + ")")
        self.statusBar().showMessage(msg)
        if self.items:
            self.idx = -1
            self.goto(min(index, len(self.items) - 1))
        else:
            self.canvas.img = None
            self.canvas.update()
        if notes:
            QMessageBox.information(self, "Import notes", "\n\n".join(notes))

    # -- navigation / state ------------------------------------------------
    def cur(self):
        return self.items[self.idx] if 0 <= self.idx < len(self.items) else None

    def get_preview(self, path):
        if path in self.previews:
            self.previews.move_to_end(path)
        else:
            pil, _ = core.load_preview(path)
            self.previews[path] = (pil, pil_to_qimage(pil))
            while len(self.previews) > 8:
                self.previews.popitem(last=False)
        return self.previews[path]

    def goto(self, i):
        if not self.items:
            return
        i = max(0, min(len(self.items) - 1, i))
        try:
            pil, q0 = self.get_preview(self.items[i].path)
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(f"Could not load {self.items[i].name}: {e}")
            return
        self.idx, self.cur_pil, self.cur_q0 = i, pil, q0
        self.list.blockSignals(True)
        self.list.setCurrentRow(i)
        self.list.blockSignals(False)
        self._push_image(True)
        self._refresh_panels()
        self._schedule_save()

    def step(self, d):
        if self.cur():
            self.goto(self.idx + d)

    def accept(self):
        self._set_status("accepted")

    def reject(self):
        self._set_status("rejected")

    def _set_status(self, status):
        it = self.cur()
        if not it:
            return
        it.status = status
        self._row(self.idx)
        if self.idx < len(self.items) - 1:
            self.goto(self.idx + 1)
        else:
            self._refresh_panels()
            self._schedule_save()
            self.statusBar().showMessage("Reached the last image.")

    def _row(self, i):
        it, li = self.items[i], self.list.item(i)
        li.setText(f"{STATUS_SYMBOL[it.status]} {it.name}")
        if it.status == "unreviewed":
            li.setBackground(QBrush())
            li.setForeground(QBrush())
        else:
            li.setBackground(QBrush(QColor(STATUS_STYLE[it.status][1])))
            li.setForeground(QBrush(QColor("white")))

    # -- editing -----------------------------------------------------------
    def _push_image(self, reset_view):
        it = self.cur()
        if it.exposure or it.contrast:
            q = pil_to_qimage(core.adjust(self.cur_pil, it.exposure, it.contrast))
        else:
            q = self.cur_q0
        self.canvas.set_image(q, self.cur_q0, it.size[0], it.size[1], it.crop, reset_view)
        self.canvas.setFocus()

    def bump(self, what, sign):
        it = self.cur()
        if not it:
            return
        if what == "exposure":
            it.exposure = round(max(-5.0, min(5.0, it.exposure + sign * self.ev_step.value())), 3)
        else:
            it.contrast = round(max(-0.9, min(2.0, it.contrast + sign * self.con_step.value())), 3)
        self._push_image(False)
        self._refresh_panels()
        self._schedule_save()

    def reset_adjust(self, auto):
        it = self.cur()
        if it:
            it.exposure, it.contrast = (it.auto_exposure, it.auto_contrast) if auto else (0.0, 0.0)
            self._push_image(False)
            self._refresh_panels()
            self._schedule_save()

    def reset_crop(self, auto):
        it = self.cur()
        if it:
            it.crop = list(it.auto_crop) if auto else [0.0, 0.0, float(it.size[0]), float(it.size[1])]
            self.canvas.set_crop(it.crop)
            self._refresh_panels()
            self._schedule_save()

    def _crop_changed(self):
        it = self.cur()
        if it:
            it.crop = list(self.canvas.crop)
            self._refresh_panels()
            self._schedule_save()

    def swap_aspect(self):
        data = self.aspect_combo.currentData()
        if not isinstance(data, float) or data == 1.0:
            self.statusBar().showMessage("Pick a portrait/landscape ratio preset to swap.")
            return
        for i in range(self.aspect_combo.count()):
            d = self.aspect_combo.itemData(i)
            if isinstance(d, float) and abs(d * data - 1) < 1e-9:
                self.aspect_combo.setCurrentIndex(i)
                return

    def _toggle_preview(self, on):
        self.canvas.crop_preview = on
        self.canvas.update()

    # -- metadata ----------------------------------------------------------
    def _check(self, edit, kind):
        try:
            v = core.parse_coord(edit.text(), kind)
            edit.setStyleSheet("")
            return v
        except ValueError as e:
            edit.setStyleSheet("border: 1px solid #d33;")
            self.statusBar().showMessage(f"Invalid {'latitude' if kind == 'lat' else 'longitude'}: {e}")
            return None

    def _commit_meta(self):
        it = self.cur()
        if not it:
            return
        lat, lon = self._check(self.lat_edit, "lat"), self._check(self.lon_edit, "lon")
        it.location_name = self.name_edit.text().strip()
        if lat is not None:
            it.lat = lat
        if lon is not None:
            it.lon = lon
        self._schedule_save()
        self.canvas.setFocus()

    def _refresh_loc_combo(self):
        self.loc_combo.clear()
        self.loc_combo.addItem("\u2014 saved locations \u2014")
        for loc in self.locations:
            self.loc_combo.addItem(loc["name"])

    def _pick_location(self, i):
        it = self.cur()
        if i <= 0 or not it:
            return
        loc = self.locations[i - 1]
        it.location_name, it.lat, it.lon = loc["name"], loc["lat"], loc["lon"]
        self._refresh_panels()
        self._schedule_save()

    def _field_location(self):
        name = self.name_edit.text().strip()
        lat, lon = self._check(self.lat_edit, "lat"), self._check(self.lon_edit, "lon")
        if not name or not lat or not lon:
            QMessageBox.warning(self, "Location", "Enter a name and valid latitude and longitude first.")
            return None
        return {"name": name, "lat": lat, "lon": lon}

    def loc_save_new(self):
        loc = self._field_location()
        if loc:
            self.locations = [l for l in self.locations if l["name"] != loc["name"]] + [loc]
            core.save_locations(self.locations)
            self._refresh_loc_combo()
            self.loc_combo.setCurrentIndex(len(self.locations))

    def loc_update(self):
        i = self.loc_combo.currentIndex() - 1
        loc = self._field_location() if i >= 0 else None
        if i < 0:
            QMessageBox.information(self, "Location", "Choose a saved location to update first.")
        elif loc:
            self.locations[i] = loc
            core.save_locations(self.locations)
            self._refresh_loc_combo()
            self.loc_combo.setCurrentIndex(i + 1)

    def loc_delete(self):
        i = self.loc_combo.currentIndex() - 1
        if i >= 0 and QMessageBox.question(self, "Delete", f"Delete saved location '{self.locations[i]['name']}'?") == QMessageBox.Yes:
            del self.locations[i]
            core.save_locations(self.locations)
            self._refresh_loc_combo()

    def apply_to_selected(self):
        src = self.cur()
        if not src:
            return
        self._commit_meta()
        rows = {self.list.row(li) for li in self.list.selectedItems()}
        for r in rows:
            t = self.items[r]
            t.location_name, t.lat, t.lon = src.location_name, src.lat, src.lon
        self._schedule_save()
        self.statusBar().showMessage(f"Applied location to {len(rows)} image(s).")

    # -- panels ------------------------------------------------------------
    def _refresh_panels(self):
        it = self.cur()
        if not it:
            return
        self.ev_lbl.setText(f"Exposure: {it.exposure:+.2f} EV   (auto {it.auto_exposure:+.2f})")
        self.con_lbl.setText(f"Contrast: {it.contrast:+.2f}   (auto {it.auto_contrast:+.2f})")
        x, y, w, h = it.crop
        self.crop_lbl.setText(f"Crop: {w:.0f} x {h:.0f} px at ({x:.0f}, {y:.0f})\nOriginal: {it.size[0]} x {it.size[1]}   {it.note}")
        for e, v in ((self.name_edit, it.location_name), (self.lat_edit, it.lat), (self.lon_edit, it.lon)):
            e.setText(v)
            e.setStyleSheet("")
        text, colour = STATUS_STYLE[it.status]
        self.status_lbl.setText(text)
        self.status_lbl.setStyleSheet(f"background:{colour}; color:white; font-weight:bold; padding:6px; border-radius:4px;")
        n = len(self.items)
        acc = sum(i.status == "accepted" for i in self.items)
        rej = sum(i.status == "rejected" for i in self.items)
        self.progress_lbl.setText(f"{it.name}   |   Image {self.idx + 1} / {n}   |   accepted {acc}, rejected {rej}, unreviewed {n - acc - rej}")

    # -- persistence -------------------------------------------------------
    def _schedule_save(self):
        self._save_timer.start()

    def save_session(self):
        if self.folder and self.items:
            try:
                core.save_session(self.folder, self.items, max(self.idx, 0))
            except OSError as e:
                self.statusBar().showMessage(f"Could not save session: {e}")

    def closeEvent(self, e):
        self.save_session()
        self.settings.setValue("ev_step", self.ev_step.value())
        self.settings.setValue("con_step", self.con_step.value())
        super().closeEvent(e)

    # -- export ------------------------------------------------------------
    def browse_out(self):
        d = QFileDialog.getExistingDirectory(self, "Output folder", self.out_edit.text())
        if d:
            self.out_edit.setText(d)

    def export(self):
        accepted = [copy.deepcopy(i) for i in self.items if i.status == "accepted"]
        out = self.out_edit.text().strip()
        if not accepted:
            QMessageBox.information(self, "Export", "No accepted images to export.")
            return
        if not out:
            QMessageBox.warning(self, "Export", "Choose an output folder first.")
            return
        self.settings.setValue("out_dir", out)
        self.settings.setValue("quality", self.quality.value())
        w = ExportWorker(accepted, out, self.quality.value())
        dlg = QProgressDialog("Exporting\u2026", None, 0, len(accepted), self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        w.progress.connect(lambda i, n: dlg.setValue(i))
        w.finished.connect(lambda: self._export_done(w, dlg, out))
        self._export = w
        w.start()

    def _export_done(self, w, dlg, out):
        dlg.close()
        n = len(self.items)
        acc = sum(i.status == "accepted" for i in self.items)
        rej = sum(i.status == "rejected" for i in self.items)
        bad = [r for r in w.results if not r[1]]
        text = (f"Imported: {n}\nAccepted: {acc}\nRejected: {rej}\nUnreviewed: {n - acc - rej}\n"
                f"Exported: {len(w.results) - len(bad)}\nFailed: {len(bad)}\n\nOutput: {out}")
        if bad:
            text += "\n\nFailures:\n" + "\n".join(f"- {name}: {why}" for name, _, why in bad)
        QMessageBox.information(self, "Export summary", text)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Auto Cropper")
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    if len(sys.argv) > 1 and Path(sys.argv[1]).is_dir():
        QTimer.singleShot(0, lambda: win.start_import(sys.argv[1]))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
