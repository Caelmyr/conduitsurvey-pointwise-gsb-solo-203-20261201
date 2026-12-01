"""Original image decoding, explicit visibility masks and canonical working planes."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .imaging.values import InputError
from .survey import asset_name

MAX_UPLOAD = 14 * 1024 * 1024
MAX_PIXELS = 1100000
MAX_EDGE = 1600
FORMATS = {"PNG": "image/png", "TIFF": "image/tiff", "JPEG": "image/jpeg", "WEBP": "image/webp"}
WORKING_LIMIT = 17 * 1024 * 1024


@dataclass(frozen=True)
class Asset:
    name: str
    mime: str
    raw: bytes

    @property
    def key(self):
        return sha256(self.raw).hexdigest()

    def info(self):
        return {"name": self.name, "mime": self.mime, "sha256": self.key, "bytes": len(self.raw)}


@dataclass(frozen=True)
class Detector:
    rgb: np.ndarray
    valid: np.ndarray
    reason: np.ndarray
    metadata: object

    @property
    def shape(self):
        return self.valid.shape


@dataclass(frozen=True)
class GeometryScale:
    mm_per_pixel: float
    arc_mm_per_pixel: float


@dataclass(frozen=True)
class Imported:
    original: Asset
    mask: Asset | None
    working: Asset
    width: int
    height: int
    orientation: int
    counts: dict

    def details(self):
        return {
            "original": self.original.info(),
            "independent_mask": self.mask.info() if self.mask else None,
            "working": self.working.info(),
            "width": self.width,
            "height": self.height,
            "original_exif_orientation": self.orientation,
            "support": self.counts,
        }


def upload_bytes(stream, description, limit=MAX_UPLOAD):
    data = stream.read(limit + 1) if hasattr(stream, "read") else stream
    if not isinstance(data, bytes) or not 0 < len(data) <= limit:
        raise InputError(f"The {description} must be a nonempty file within {limit // (1024 * 1024)} MiB.")
    return data


def validate_dims(width, height):
    if min(width, height) < 8:
        raise InputError("An inspection image needs at least eight pixels on each side.")
    if max(width, height) > MAX_EDGE or width * height > MAX_PIXELS:
        raise InputError("The image exceeds the 1,600 pixel edge or 1.1 megapixel limit.")


def _decode(raw, name, *, mask=False):
    try:
        with Image.open(BytesIO(raw)) as image:
            validate_dims(*image.size)
            fmt = image.format
            if fmt not in FORMATS or getattr(image, "n_frames", 1) != 1:
                raise InputError("Use a single PNG, TIFF, JPEG or WebP photograph.")
            orientation = image.getexif().get(274, 1)
            frame = ImageOps.exif_transpose(image)
            if mask:
                if frame.mode not in ("1", "L"):
                    raise InputError("The independent support mask must be a grayscale image.")
                data = np.array(frame.convert("L")) >= 128
            else:
                if frame.mode not in {"RGB", "RGBA", "L", "LA", "P", "CMYK"}:
                    raise InputError("Use an 8-bit RGB or grayscale inspection photo.")
                data = np.array(frame.convert("RGBA"), dtype=np.uint8)
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise InputError("The image could not be decoded at its declared size.") from exc
    return Asset(name, FORMATS[fmt], raw), data, int(orientation)


def prepare_import(photo, filename, support=None, support_name=None):
    raw = upload_bytes(photo, "photograph")
    original, rgba, orientation = _decode(raw, asset_name(filename, "wall.png"))
    common = rgba[:, :, 3] == 255
    independent = None
    allowed = np.ones(common.shape, dtype=bool)
    if support is not None:
        mask_raw = upload_bytes(support, "support image")
        independent, allowed, _ = _decode(mask_raw, asset_name(support_name, "support.png"), mask=True)
        if allowed.shape != common.shape:
            raise InputError("The support image must match the oriented photograph dimensions.")
    keep = common & allowed
    if not keep.any():
        raise InputError("This capture has no fully measured source pixels.")
    reason = np.where(~allowed, 2, 0).astype(np.uint8) | np.where(~common, 1, 0).astype(np.uint8)
    buffer = BytesIO()
    np.savez_compressed(buffer, rgb=rgba[:, :, :3].copy(), valid=keep, reason=reason)
    working = Asset("working.npz", "application/octet-stream", buffer.getvalue())
    counts = {
        "total": int(keep.size),
        "measured": int(keep.sum()),
        "alpha_missing": int((~common).sum()),
        "masked": int((~allowed).sum()),
        "both": int((~common & ~allowed).sum()),
    }
    height, width = keep.shape
    return Imported(original, independent, working, width, height, orientation, counts)


def decode_working(data, scale, arc_scale=None):
    if len(data) > WORKING_LIMIT:
        raise InputError("The stored working plane is too large.")
    try:
        with ZipFile(BytesIO(data)) as archive:
            if set(archive.namelist()) != {"rgb.npy", "valid.npy", "reason.npy"}:
                raise InputError("The working plane is missing source arrays.")
            bound = MAX_PIXELS * 5 + 1800
            if sum(info.file_size for info in archive.infolist()) > bound:
                raise InputError("The working raster exceeds its uncompressed limit.")
        with np.load(BytesIO(data), allow_pickle=False) as arrays:
            rgb = arrays["rgb"]
            valid = arrays["valid"]
            reason = arrays["reason"]
    except (BadZipFile, ValueError, TypeError, EOFError, OSError) as exc:
        raise InputError("The saved working raster could not be read.") from exc
    if valid.ndim != 2 or valid.dtype != bool or rgb.shape != (*valid.shape, 3) or rgb.dtype != np.uint8:
        raise InputError("The saved color and support arrays disagree.")
    if reason.shape != valid.shape or reason.dtype != np.uint8 or np.any(reason > 3):
        raise InputError("The saved coverage reasons are invalid.")
    if not np.array_equal(valid, reason == 0):
        raise InputError("The saved coverage does not match its reasons.")
    validate_dims(valid.shape[1], valid.shape[0])
    return Detector(rgb, valid, reason, GeometryScale(scale, scale if arc_scale is None else arc_scale))


def native_reason(code):
    return ("measured", "source-alpha", "independent-mask", "alpha-and-mask")[int(code)]
