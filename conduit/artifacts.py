"""Evidence formats for full source readouts, reports, and independent review."""

from csv import DictReader, DictWriter
from io import BytesIO, StringIO
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .imaging.render import png_bytes
from .imaging.values import InputError
from .intake import Asset
from .result import to_json
from .store import json_text

ARRAY_LIMIT = 40 * 1024 * 1024
FILE_TYPES = {
    ".json": "application/json", ".csv": "text/csv; charset=utf-8", ".png": "image/png",
    ".npz": "application/octet-stream", ".pdf": "application/pdf", ".html": "text/html; charset=utf-8",
}


def positive_title(value):
    return str(value).replace("_", " ").capitalize()


def table_csv(columns, rows):
    if not columns:
        return None
    stream = StringIO(newline="")
    writer = DictWriter(stream, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        items = {}
        for key, value in row.items():
            value = to_json(value)
            items[key] = json_text(value) if isinstance(value, (list, dict)) else value
        writer.writerow(items)
    return Asset("measurements.csv", FILE_TYPES[".csv"], stream.getvalue().encode("utf-8-sig"))


def arrays_out(layers):
    if not layers:
        return None
    packed = {}
    for name, data in layers.items():
        if data.dtype.kind not in "bfiuf" or data.ndim not in (2, 3):
            raise RuntimeError(f"Unsupported numeric layer {name}.")
        if data.dtype.kind == "f":
            data = data.astype(np.float32, copy=False)
        packed[name] = data
    if sum(value.nbytes for value in packed.values()) > ARRAY_LIMIT:
        raise InputError("Narrow the analysis window before saving numeric evidence.")
    stream = BytesIO()
    np.savez_compressed(stream, **packed)
    return Asset("planes.npz", FILE_TYPES[".npz"], stream.getvalue())


def arrays_in(data):
    try:
        with ZipFile(BytesIO(data)) as archive:
            items = archive.infolist()
            if not 0 < len(items) <= 30 or sum(info.file_size for info in items) > ARRAY_LIMIT + 15000:
                raise InputError("The numeric evidence exceeds its plane limit.")
            if len({info.filename for info in items}) != len(items):
                raise InputError("A numeric evidence plane is repeated.")
            for item in items:
                path = PurePosixPath(item.filename)
                if len(path.parts) != 1 or path.suffix != ".npy":
                    raise InputError("Numeric evidence must contain only named raster arrays.")
        with np.load(BytesIO(data), allow_pickle=False) as values:
            arrays = {name: values[name] for name in values.files}
    except (BadZipFile, ValueError, EOFError, TypeError, OSError) as exc:
        raise InputError("The saved numeric evidence could not be read.") from exc
    for key, value in arrays.items():
        if value.ndim not in (2, 3) or value.dtype.kind not in "bfiuf":
            raise InputError(f"The raster array {key} is invalid.")
    return arrays


def result_assets(result):
    visual = None
    if result.drawing is not None:
        visual = Asset("observation.png", FILE_TYPES[".png"], png_bytes(result.drawing))
    return [asset for asset in (visual, table_csv(result.columns, result.rows), arrays_out(result.layers)) if asset]


def rgb_preview(data):
    with Image.open(BytesIO(data)) as image:
        return image.convert("RGB")


def format_value(value):
    if value is None:
        return "Unavailable"
    if isinstance(value, float):
        return f"{value:.5g}"
    if isinstance(value, dict):
        return ", ".join(f"{name} {format_value(count)}" for name, count in value.items())
    if isinstance(value, list):
        return ", ".join(format_value(item) for item in value)
    return str(value)


def _font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default()


def _safe_font_text(font, value):
    try:
        font.getbbox(value)
    except UnicodeError:
        return value.encode("latin1", "replace").decode("latin1")
    return value


def _wrap(draw, text, font, max_width):
    text = _safe_font_text(font, text)
    completed = []
    for paragraph in text.splitlines() or [""]:
        line = ""
        for word in paragraph.split() or [""]:
            joined = (line + " " + word).strip()
            if line and draw.textlength(joined, font=font) > max_width:
                completed.append(line)
                line = word
            else:
                line = joined
        completed.append(line)
    return completed


class Sheet:
    def __init__(self):
        self.pages = []
        self.page = None
        self.draw = None
        self.y = 0
        self.start_page()

    def start_page(self):
        self.page = Image.new("RGB", (1100, 1500), (248, 250, 250))
        self.pages.append(self.page)
        self.draw = ImageDraw.Draw(self.page)
        self.draw.rectangle((0, 0, 1100, 15), fill=(49, 111, 113))
        self.y = 76

    def prep(self, height):
        if self.y + height > 1420:
            self.start_page()

    def write(self, text, size=24, color=(36, 45, 55), *, bold=False, after=12):
        font = _font(size, bold)
        for line in _wrap(self.draw, str(text), font, 945):
            self.prep(size + 12)
            self.draw.text((76, self.y), line, fill=color, font=font)
            self.y += size + 9
        self.y += after

    def line(self):
        self.prep(38)
        self.draw.line((76, self.y + 8, 1024, self.y + 8), fill=(192, 209, 210), width=2)
        self.y += 30

    def visual(self, image):
        image.thumbnail((948, 600))
        self.prep(image.height + 26)
        self.page.paste(image, (76, self.y))
        self.y += image.height + 24

    def finish(self):
        for i, page in enumerate(self.pages, 1):
            draw = ImageDraw.Draw(page)
            draw.text((76, 1443), f"ConduitSurvey   ·   {i} / {len(self.pages)}", font=_font(19), fill=(79, 96, 100))
        stream = BytesIO()
        head, *tail = self.pages
        head.save(stream, "PDF", resolution=125, save_all=True, append_images=tail)
        return Asset("review-sheet.pdf", FILE_TYPES[".pdf"], stream.getvalue())


def review_pdf(pipe, reading, image=None):
    sheet = Sheet()
    sheet.write(pipe["title"], 42, bold=True)
    sheet.write(f"{pipe['asset_code']}  ·  {pipe['datum']}", 25, (60, 91, 92))
    if pipe["synthetic"]:
        sheet.write("Synthetic training material", 23, (141, 82, 38), bold=True)
    sheet.line()
    sheet.write(reading["title"], 34, bold=True)
    sheet.write(reading["explanation"])
    if image:
        sheet.visual(rgb_preview(image))
    if reading["summary"]:
        sheet.line()
        for key, value in reading["summary"].items():
            sheet.write(f"{positive_title(key)}  ·  {format_value(value)}", 21)
    for item in reading["sources"]:
        geo = item["geometry"]
        sheet.write(f"{item['title']}  ·  {geo['captured_at']}", 23, bold=True)
        sheet.write(f"Station {geo['station_mm']} mm   Clock {geo['clock_deg']} degrees", 21)
        sheet.write(f"Original SHA-256 {item['source']['original']['sha256']}", 17, (79, 96, 100))
    if reading.get("decisions"):
        sheet.line()
        for note in reading["decisions"]:
            sheet.write(f"{note['status']}  ·  {note['reviewer']}  ·  {note['created_at']}", 21, bold=True)
            if note["note"]:
                sheet.write(note["note"], 19)
    return sheet.finish()

def verify_attachments(reading, library):
    checks = []
    attachments = reading["attachments"]
    for name, expected in attachments.items():
        asset = library.asset(expected["sha256"], filename=expected["name"])
        integrity = len(asset.raw) == expected["bytes"] and asset.key == expected["sha256"]
        entry = {"attachment": name, "sha256": asset.key, "bytes": len(asset.raw), "verified": integrity}
        if name == "observation.png":
            with Image.open(BytesIO(asset.raw)) as preview:
                preview.load()
                entry["dimensions"] = list(preview.size)
                entry["pixel_mode"] = preview.mode
            coordinate_shape = reading["coordinates"]
            if coordinate_shape.get("kind") in ("source", "crop"):
                dims = [coordinate_shape["width"], coordinate_shape["height"]]
                entry["matches_coordinates"] = entry["dimensions"] == dims
                entry["verified"] = entry["verified"] and entry["matches_coordinates"]
            if coordinate_shape.get("kind") == "pipe-wall":
                dims = coordinate_shape["shape"][::-1]
                entry["matches_coordinates"] = entry["dimensions"] == dims
                entry["verified"] = entry["verified"] and entry["matches_coordinates"]
        elif name == "measurements.csv":
            stream = StringIO(asset.raw.decode("utf-8-sig"), newline="")
            reader = DictReader(stream)
            row_count = sum(1 for row in reader)
            entry["row_count"] = row_count
            entry["columns"] = reader.fieldnames
            entry["verified"] = entry["verified"] and row_count == reading["row_count"]
            entry["verified"] = entry["verified"] and reader.fieldnames == reading["columns"]
        elif name == "planes.npz":
            planes = arrays_in(asset.raw)
            entry["planes"] = {
                key: {"shape": list(value.shape), "dtype": str(value.dtype)}
                for key, value in planes.items()
            }
        checks.append(entry)
    return {"verified": all(check["verified"] for check in checks), "attachments": checks}
