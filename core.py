"""Core (GUI-free) logic for Auto Cropper: detection, crops, enhancement,
metadata, export and session persistence."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from dataclasses import dataclass, field, asdict, fields
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile, ImageOps
from PIL.TiffImagePlugin import IFDRational

RAW_EXT = {".cr2", ".cr3", ".crw", ".nef", ".nrw", ".arw", ".srf", ".sr2", ".dng", ".orf", ".rw2", ".raf",
           ".pef", ".srw", ".raw", ".rwl", ".3fr", ".erf", ".kdc", ".dcr", ".mrw", ".mos", ".iiq", ".mef"}
SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"} | RAW_EXT
RAW_GAMMA = (2.4, 12.92)  # sRGB transfer curve for developed RAW output
PREVIEW_EDGE = 1800
GPS_IFD = 0x8825
STRUCTURAL_TAGS = (0x014A, 256, 257, 258, 259, 262, 266, 273, 277, 278, 279, 284, 317, 320, 322, 323, 324, 325, 338, 339, 347)
ImageFile.MAXBLOCK = 2 ** 26  # large encoder buffer: JPEG optimize=True needs it for big/noisy images
DATA_DIR = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "autocropper"


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------
@dataclass
class ImageItem:
    path: str
    size: list = field(default_factory=lambda: [0, 0])  # oriented (w, h) in px
    status: str = "unreviewed"                          # unreviewed|accepted|rejected
    crop: list = field(default_factory=list)            # x, y, w, h in original px
    auto_crop: list = field(default_factory=list)
    exposure: float = 0.0                               # EV stops
    contrast: float = 0.0                               # -1..+1
    auto_exposure: float = 0.0
    auto_contrast: float = 0.0
    location_name: str = ""
    lat: str = ""                                       # kept as text: arbitrary precision
    lon: str = ""
    note: str = ""

    @property
    def name(self) -> str:
        return Path(self.path).name

    @classmethod
    def from_dict(cls, d: dict) -> "ImageItem":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def scan_folder(folder) -> list[Path]:
    return sorted(
        (p for p in Path(folder).iterdir()
         if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in SUPPORTED_EXT),
        key=lambda p: p.name.lower(),
    )


def is_raw(path) -> bool:
    return Path(path).suffix.lower() in RAW_EXT


def _rawpy():
    try:
        import rawpy
        return rawpy
    except ImportError:
        raise RuntimeError("RAW support needs rawpy (pip install rawpy)") from None


def to_rgb(im: Image.Image) -> Image.Image:
    if im.mode == "RGB":
        return im
    if im.mode.startswith("I") or im.mode == "F":  # 16/32-bit greyscale
        a = np.asarray(im, dtype=np.float32)
        a = a / (65535.0 if a.max() > 255 else 255.0)
        return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).convert("RGB")
    return im.convert("RGB")


def load_preview(path, max_edge: int = PREVIEW_EDGE):
    """Return (RGB preview image, oriented original size). Uses JPEG draft mode
    so large files are decoded quickly and never held at full resolution."""
    if is_raw(path):
        return _load_raw_preview(path, max_edge)
    with Image.open(path) as im:
        orient = im.getexif().get(0x0112, 1)
        w, h = im.size
        if orient in (5, 6, 7, 8):
            w, h = h, w
        im.draft("RGB", (max_edge, max_edge))
        im = to_rgb(ImageOps.exif_transpose(im))
        im.thumbnail((max_edge, max_edge), Image.LANCZOS)
        return im, (w, h)


def _load_raw_preview(path, max_edge):
    """Quick developed preview of a RAW file (half-size demosaic, camera white
    balance). Returns (preview, estimated full-size oriented dimensions)."""
    rawpy = _rawpy()
    with rawpy.imread(str(path)) as raw:
        s = raw.sizes
        w, h = (s.height, s.width) if s.flip in (5, 6) else (s.width, s.height)
        rgb = raw.postprocess(half_size=True, use_camera_wb=True, gamma=RAW_GAMMA, output_bps=8)
    im = Image.fromarray(rgb)
    if abs(im.width / im.height - w / h) > 0.02 * (w / h):  # unusual sensor layout: trust the output
        w, h = im.width * 2, im.height * 2
    im.thumbnail((max_edge, max_edge), Image.LANCZOS)
    return im, (w, h)


def _load_ifds(exif: Image.Exif) -> Image.Exif:
    """Pillow reads Exif sub-IFDs lazily from the still-open file; force that now."""
    for tag in (0x8769, 0x8825, 0xA005):
        exif.get_ifd(tag)
    return exif


def _raw_exif(raw, path) -> Image.Exif:
    """Metadata for a RAW file. Candidates: the file itself (when Pillow can
    parse it, i.e. TIFF-based RAWs) and the embedded JPEG preview. The one with
    capture data (Exif sub-IFD) wins; the MakerNote is dropped because its
    offsets are only valid inside the original file."""
    rawpy = _rawpy()
    found = []
    try:
        with Image.open(path) as pi:
            found.append(_load_ifds(pi.getexif()))
    except Exception:  # noqa: BLE001
        pass
    try:
        t = raw.extract_thumb()
        if t.format == rawpy.ThumbFormat.JPEG:
            with Image.open(io.BytesIO(t.data)) as ti:
                found.append(_load_ifds(ti.getexif()))
    except Exception:  # noqa: BLE001
        pass
    found = [e for e in found if len(e)]
    exif = next((e for e in found if e.get_ifd(0x8769)), found[0] if found else Image.Exif())
    sub = dict(exif.get_ifd(0x8769))
    if 0x927C in sub:
        del sub[0x927C]
        exif[0x8769] = sub
    return exif


# --------------------------------------------------------------------------
# Detection and crop proposal
# --------------------------------------------------------------------------
_detector = None
_detector_error: str | None = None


def detector_error() -> str | None:
    return _detector_error


def detect_birds(im: Image.Image):
    """Return [(x0, y0, x1, y1, conf)] in `im` pixel coords, or None if the
    detector is unavailable (ultralytics missing / model download failed)."""
    global _detector, _detector_error
    if _detector_error:
        return None
    try:
        if _detector is None:
            from ultralytics import YOLO  # imported lazily: optional, heavy
            _detector = YOLO(os.environ.get("AUTOCROP_MODEL", "yolov8m.pt"))
        arr = np.asarray(im)[:, :, ::-1]  # ultralytics expects BGR for arrays
        res = _detector.predict(arr, classes=[14], conf=0.2, imgsz=1280, verbose=False)[0]
        return [(*[float(v) for v in b.xyxy[0].tolist()], float(b.conf[0])) for b in res.boxes]
    except Exception as e:  # noqa: BLE001
        _detector_error = f"{type(e).__name__}: {e}"
        return None


def pick_primary(boxes, W, H):
    """Primary subject = large, confident and reasonably central."""
    def score(b):
        x0, y0, x1, y1, c = b
        area = max((x1 - x0) * (y1 - y0), 1) / (W * H)
        dx, dy = ((x0 + x1) / 2 - W / 2) / W, ((y0 + y1) / 2 - H / 2) / H
        return c * math.sqrt(area) * (1 - min(1.0, math.hypot(dx, dy)) * 0.5)
    return max(boxes, key=score)


def propose_crop(box, W, H, pad=2.0, min_width=640):
    """Crop around `box` (original px) with context, using the image's own aspect."""
    x0, y0, x1, y1 = box
    bw, bh = max(x1 - x0, 1), max(y1 - y0, 1)
    cx, cy, a = (x0 + x1) / 2, (y0 + y1) / 2, W / H
    w, h = bw * pad, bh * pad
    if w / h < a:
        w = h * a
    else:
        h = w / a
    m = min(min_width, W)
    if w < m:
        h, w = h * m / w, m
    s = min(1.0, W / w, H / h)
    w, h = w * s, h * s
    return [min(max(cx - w / 2, 0), W - w), min(max(cy - h / 2, 0), H - h), w, h]


def auto_adjust(prev: Image.Image, crop_prev):
    """Gentle exposure/contrast proposal measured on the cropped region."""
    x, y, w, h = [int(round(v)) for v in crop_prev]
    reg = prev.crop((x, y, x + max(w, 1), y + max(h, 1))).convert("L")
    lum = np.asarray(reg, dtype=np.float32) / 255.0
    med = max(float(np.median(lum)), 0.02)
    ev = max(-1.0, min(1.0, 2.2 * math.log2(0.45 / med) * 0.6))
    p = float(np.percentile(lum, 99.5))
    if ev > 0 and p > 0.01:  # never brighten into clipped highlights
        ev = min(ev, max(2.2 * math.log2(0.98 / p), 0.0))
    s = max(float(lum.std()), 0.02)
    con = max(-0.15, min(0.3, 0.5 * (0.22 / s - 1)))
    return round(ev, 2), round(con, 2)


def analyse(path, prev: Image.Image, size) -> ImageItem:
    W, H = size
    sc = prev.width / W
    item = ImageItem(str(path), [W, H])
    boxes = detect_birds(prev)
    crop = [0.0, 0.0, float(W), float(H)]
    if boxes:
        b = pick_primary(boxes, prev.width, prev.height)
        crop = propose_crop([v / sc for v in b[:4]], W, H)
        item.note = f"{len(boxes)} bird(s) detected"
    elif boxes is None:
        item.note = "detector unavailable - full frame"
    else:
        item.note = "no birds detected - full frame"
    item.crop = item.auto_crop = [float(v) for v in crop]
    ev, con = auto_adjust(prev, [v * sc for v in crop])
    item.exposure = item.auto_exposure = ev
    item.contrast = item.auto_contrast = con
    return item


# --------------------------------------------------------------------------
# Enhancement (pointwise, so a LUT gives identical preview and export)
# --------------------------------------------------------------------------
def make_lut(ev: float, con: float) -> list[int]:
    x = np.arange(256, dtype=np.float32) / 255.0
    x = x * 2.0 ** (ev / 2.2)          # linear-light gain, expressed in ~gamma 2.2 space
    x = (x - 0.5) * (1.0 + con) + 0.5  # contrast about mid-grey
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8).tolist()


def adjust(im: Image.Image, ev: float, con: float) -> Image.Image:
    if not ev and not con:
        return im
    return im.point(make_lut(ev, con) * 3)


# --------------------------------------------------------------------------
# Metadata
# --------------------------------------------------------------------------
def parse_coord(text: str, kind: str) -> str:
    """Validate a latitude/longitude; returns the text unchanged (no rounding)."""
    t = text.strip()
    if not t:
        return ""
    try:
        d = Decimal(t)
    except InvalidOperation:
        raise ValueError("not a number") from None
    lim = 90 if kind == "lat" else 180
    if not d.is_finite() or abs(d) > lim:
        raise ValueError(f"must be between -{lim} and {lim}")
    return t


def _dms(value: Decimal):
    """Decimal degrees -> EXIF (deg, min, sec) rationals, using the most
    decimal places in the seconds that a 32-bit EXIF rational allows."""
    v = abs(value)
    deg = int(v)
    rem = (v - deg) * 60
    minute = int(rem)
    sec = (rem - minute) * 60
    k = 9
    while k > 0 and (sec * Decimal(10) ** k).to_integral_value() >= 2 ** 32:
        k -= 1
    num = int((sec * Decimal(10) ** k).to_integral_value(rounding=ROUND_HALF_EVEN))
    return (IFDRational(deg, 1), IFDRational(minute, 1), IFDRational(num, 10 ** k))


def apply_location(exif: Image.Exif, item: ImageItem) -> None:
    has_lat, has_lon = bool(item.lat.strip()), bool(item.lon.strip())
    if has_lat != has_lon:
        raise ValueError("latitude and longitude must both be set")
    if not (has_lat or item.location_name.strip()):
        return  # nothing to change: keep any existing GPS data untouched
    gps = dict(exif.get_ifd(GPS_IFD))
    if has_lat:
        la, lo = Decimal(parse_coord(item.lat, "lat")), Decimal(parse_coord(item.lon, "lon"))
        gps[0] = b"\x02\x03\x00\x00"
        gps[1], gps[2] = ("N" if la >= 0 else "S"), _dms(la)
        gps[3], gps[4] = ("E" if lo >= 0 else "W"), _dms(lo)
    name = item.location_name.strip()
    if name:  # GPSAreaInformation: 8-byte charset prefix + text
        try:
            gps[28] = b"ASCII\x00\x00\x00" + name.encode("ascii")
        except UnicodeEncodeError:
            gps[28] = b"UNICODE\x00" + name.encode("utf-16-be")
    exif[GPS_IFD] = gps


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------
def unique_path(folder: Path, name: str) -> Path:
    p = folder / name
    stem, suf, i = p.stem, p.suffix, 1
    while p.exists():
        p = folder / f"{stem}_{i}{suf}"
        i += 1
    return p


def export_item(item: ImageItem, out_dir, quality: int = 92) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src_path = Path(item.path)
    ext, out_name = src_path.suffix.lower(), src_path.name
    if is_raw(src_path):  # develop at full size; RAW itself can't be written, so output is JPEG
        with _rawpy().imread(str(src_path)) as raw:
            im = Image.fromarray(raw.postprocess(use_camera_wb=True, gamma=RAW_GAMMA, output_bps=8))
            exif = _raw_exif(raw, src_path)
        icc, ext, out_name = None, ".jpg", src_path.stem + ".jpg"
    else:
        with Image.open(src_path) as src:
            exif = _load_ifds(src.getexif())
            icc = src.info.get("icc_profile")
            im = to_rgb(ImageOps.exif_transpose(src))
            im.load()
    W, H = im.size
    x, y, w, h = item.crop
    if item.size[0] and item.size[1]:  # tolerate a small size mismatch (e.g. RAW size estimate)
        fx, fy = W / item.size[0], H / item.size[1]
        x, w, y, h = x * fx, w * fx, y * fy, h * fy
    box = (max(0, round(x)), max(0, round(y)), min(W, round(x + w)), min(H, round(y + h)))
    if box[2] - box[0] < 1 or box[3] - box[1] < 1:
        raise ValueError("empty crop")
    im = adjust(im.crop(box), item.exposure, item.contrast)

    for tag in list(exif.keys()):  # layout / DNG-only tags describe the source file, not our output
        if tag in STRUCTURAL_TAGS or 0xC612 <= tag <= 0xCFFF:
            exif.pop(tag, None)
    sub = exif.get_ifd(0x8769)  # keep the recorded pixel dimensions truthful
    if 0xA002 in sub or 0xA003 in sub:
        sub = dict(sub)
        sub[0xA002], sub[0xA003] = im.width, im.height
        exif[0x8769] = sub
    if 0x0112 in exif:
        exif[0x0112] = 1  # pixels were already rotated
    apply_location(exif, item)

    kw: dict = {}
    if ext in (".jpg", ".jpeg"):
        fmt, kw = "JPEG", dict(quality=int(quality), subsampling=0 if quality >= 90 else -1, optimize=True)
    elif ext == ".png":
        fmt = "PNG"
    elif ext in (".tif", ".tiff"):
        fmt = "TIFF"  # Pillow's libtiff path cannot embed a GPS IFD, so TIFFs are written uncompressed
    else:
        fmt, kw = "WEBP", dict(quality=int(quality))
    if len(exif):
        kw["exif"] = exif.tobytes()
    if icc:
        kw["icc_profile"] = icc

    dest = unique_path(out_dir, out_name)
    tmp = dest.with_name(dest.name + ".part")
    try:
        im.save(tmp, format=fmt, **kw)
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()
    return dest


# --------------------------------------------------------------------------
# Persistence (session + reusable locations); originals are never touched
# --------------------------------------------------------------------------
def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def session_path(folder) -> Path:
    h = hashlib.sha1(str(Path(folder).resolve()).encode()).hexdigest()[:16]
    return DATA_DIR / "sessions" / f"{h}.json"


def save_session(folder, items, index: int) -> None:
    _write_json(session_path(folder), {"folder": str(folder), "index": index,
                                       "items": [asdict(i) for i in items]})


def load_session(folder):
    try:
        d = json.loads(session_path(folder).read_text(encoding="utf-8"))
        return {i["path"]: i for i in d["items"]}, int(d.get("index", 0))
    except (OSError, ValueError, KeyError):
        return {}, 0


def load_locations() -> list[dict]:
    try:
        return json.loads((DATA_DIR / "locations.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def save_locations(locs: list[dict]) -> None:
    _write_json(DATA_DIR / "locations.json", locs)
