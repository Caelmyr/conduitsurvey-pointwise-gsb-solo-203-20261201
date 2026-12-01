"""Portable field evidence with independent photo and measurement readback."""

from dataclasses import dataclass
from hashlib import sha256
from html import escape
from io import BytesIO
import json
from pathlib import PurePosixPath
import stat
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile, ZipInfo

from .artifacts import arrays_in, format_value
from .geometry import Placement
from .imaging.values import InputError, integer, mapping, now_iso, record_id, sequence, text_value
from .intake import Asset, decode_working, prepare_import
from .measure import point_read
from .result import Source
from .store import json_asset
from .survey import Capture, Pipe

PACKET_FORMAT = "conduit-survey-evidence/1"
PACKET_INPUT_LIMIT = 46 * 1024 * 1024
PACKET_EXPANDED_LIMIT = 96 * 1024 * 1024
MEMBER_LIMIT = 92
MANIFEST_LIMIT = 450000
READING_LIMIT = 3000000


def write_zip(assets):
    bundle = BytesIO()
    with ZipFile(bundle, "w", compression=ZIP_DEFLATED, compresslevel=5) as archive:
        for name, asset in assets.items():
            item = ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            item.create_system = 3
            item.external_attr = (stat.S_IFREG | 0o644) << 16
            item.compress_type = ZIP_DEFLATED
            archive.writestr(item, asset.raw)
    data = bundle.getvalue()
    if len(data) > PACKET_INPUT_LIMIT:
        raise InputError("This evidence pack exceeds the 46 MiB download limit. Save a narrower result.")
    return Asset("conduit-inspection.zip", "application/zip", data)


def described(assets, purposes):
    return [
        {"path": name, "bytes": len(asset.raw), "sha256": asset.key, "mime": asset.mime,
         "purpose": purposes[name]}
        for name, asset in assets.items()
    ]


def filename_suffix(mime):
    formats = {"image/png": ".png", "image/jpeg": ".jpg", "image/tiff": ".tif", "image/webp": ".webp"}
    return formats.get(mime, ".bin")


def report_html(pipe, reading, includes, draw):
    head = """<!doctype html><html lang="en"><meta charset="utf-8"><title>ConduitSurvey evidence</title>
<style>body{font:16px system-ui;max-width:78ch;margin:2rem auto;padding:1rem;color:#21363c}
h1,h2{line-height:1.2}img{max-width:100%;border:1px solid #bbc9cb}
table{border-collapse:collapse}td,th{padding:.4rem;border-bottom:1px solid #dde5e6;text-align:left}
small{color:#496065}code{overflow-wrap:anywhere}p{line-height:1.55}</style>"""
    rows = "".join(
        f"<tr><th scope='row'>{escape(key.replace('_', ' ').capitalize())}</th><td>{escape(format_value(value))}</td></tr>"
        for key, value in reading["summary"].items()
    )
    files = []
    for position, source in enumerate(reading["sources"], 1):
        name = escape(source["title"])
        checksum = escape(source["source"]["original"]["sha256"])
        station = source["geometry"]["station_mm"]
        degree = source["geometry"]["clock_deg"]
        link = ""
        if includes:
            suffix = filename_suffix(source["source"]["original"]["mime"])
            link = f" · <a href='originals/{position:02d}-wall{suffix}'>Source file</a>"
        files.append(f"<li>{name} · {station:g} mm · {degree:g}°{link}<br><small>SHA-256 <code>{checksum}</code></small></li>")
    decisions = []
    for decision in reading["decisions"]:
        state = escape(decision["status"])
        by = escape(decision["reviewer"])
        note = escape(decision["note"])
        when = escape(decision["created_at"])
        decisions.append(f"<li><b>{state}</b> · {by} · {when}<br>{note}</li>")
    picture = "<img alt='Measurement view' src='results/observation.png'>" if draw else ""
    badge = "<p><b>Synthetic training material</b></p>" if pipe["synthetic"] else ""
    output = (
        f"{head}<body><header><p>ConduitSurvey field evidence</p>"
        f"<h1>{escape(pipe['title'])}</h1><p>{escape(pipe['asset_code'])} · {escape(pipe['datum'])}</p>{badge}</header>"
        f"<main><h2>{escape(reading['title'])}</h2><p>{escape(reading['explanation'])}</p>{picture}"
        f"<table>{rows}</table><h2>Source photographs</h2><ol>{''.join(files)}</ol>"
        f"<h2>Review decisions</h2><ul>{''.join(decisions)}</ul></main></body></html>"
    )
    return Asset("inspection.html", "text/html; charset=utf-8", output.encode("utf-8"))


def pipe_snapshot(pipe):
    return {
        k: pipe[k] for k in
        ("id", "title", "asset_code", "diameter_mm", "length_mm", "datum", "operator", "notes", "synthetic")
    }


def issue(library, pipe, reading, include_originals):
    assets, purposes = {}, {}

    def append(name, asset, purpose):
        assets[name] = asset
        purposes[name] = purpose

    reading_file = json_asset("reading.json", reading)
    if len(reading_file.raw) > READING_LIMIT:
        raise InputError("The saved reading has too much detail for one field packet.")
    append("reading.json", reading_file, "measurement receipt")
    for name, info in reading["attachments"].items():
        asset = library.asset(info["sha256"], filename=info["name"])
        append("results/" + name, asset, "measurement result")
    append("inspection.html", report_html(pipe, reading, include_originals, "observation.png" in reading["attachments"]),
           "offline field sheet")
    if include_originals:
        for position, entry in enumerate(reading["sources"], 1):
            source = entry["source"]
            primary = source["original"]
            raw = library.asset(primary["sha256"], filename=primary["name"])
            append(f"originals/{position:02d}-wall{filename_suffix(raw.mime)}", raw, "original camera photograph")
            mask = source["independent_mask"]
            if mask:
                witness = library.asset(mask["sha256"], filename=mask["name"])
                append(f"originals/{position:02d}-support{filename_suffix(witness.mime)}", witness,
                       "independent support mask")
    manifest = {
        "format": PACKET_FORMAT,
        "pipe": pipe_snapshot(pipe),
        "reading_id": reading["id"],
        "operation": reading["operation"],
        "source_revision": reading["source_revision"],
        "originals_included": include_originals,
        "source_count": len(reading["sources"]),
        "issued_at": now_iso(),
        "members": described(assets, purposes),
    }
    assets = {"manifest.json": json_asset("manifest.json", manifest), **assets}
    size = sum(len(asset.raw) for asset in assets.values())
    if len(assets) > MEMBER_LIMIT or size > PACKET_EXPANDED_LIMIT:
        raise InputError("There are too many source photos for one packet. Export a single reading or smaller view.")
    return write_zip(assets), manifest


def _path(raw):
    if not isinstance(raw, str) or len(raw) > 180 or chr(92) in raw or raw.startswith("/"):
        raise InputError("The evidence pack contains an invalid member name.")
    path = PurePosixPath(raw)
    if any(part in ("", ".", "..") for part in raw.split("/")) or path.as_posix() != raw:
        raise InputError("The evidence pack contains an invalid member name.")
    return raw


def _hash(raw):
    if not isinstance(raw, str) or len(raw) != 64 or any(c not in "0123456789abcdef" for c in raw):
        raise InputError("An evidence member checksum is invalid.")
    return raw


def _json(content, label):
    try:
        return mapping(json.loads(content.decode("utf-8")), label)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise InputError(f"The {label.lower()} is not readable JSON.") from exc


def _inventory(archive):
    members = archive.infolist()
    if not 3 <= len(members) <= MEMBER_LIMIT:
        raise InputError("The packet is empty or has too many members.")
    if sum(info.file_size for info in members) > PACKET_EXPANDED_LIMIT:
        raise InputError("The packet exceeds the 96 MiB expanded evidence limit.")
    names = {}
    for info in members:
        name = _path(info.filename)
        if info.is_dir() or name in names or info.flag_bits & 1:
            raise InputError("The packet contains a directory, repeated member or encrypted content.")
        if stat.S_ISLNK(info.external_attr >> 16):
            raise InputError("The packet cannot contain a link.")
        names[name] = info
    if "manifest.json" not in names or names["manifest.json"].file_size > MANIFEST_LIMIT:
        raise InputError("A readable inspection manifest is required.")
    return names


def _declared(manifest, names):
    listed = sequence(manifest.get("members"), "Evidence member inventory", 2, MEMBER_LIMIT - 1)
    table = {}
    for entry in listed:
        info = mapping(entry, "Evidence member")
        path = _path(info.get("path"))
        if path == "manifest.json" or path in table:
            raise InputError("The manifest repeats a member.")
        if path not in names:
            raise InputError("The manifest names a missing packet file.")
        size = integer(info.get("bytes"), "Evidence member length", 0, PACKET_EXPANDED_LIMIT)
        if size != names[path].file_size:
            raise InputError(f"The declared length of {path} differs from the actual file.")
        table[path] = _hash(info.get("sha256"))
    if set(names) - {"manifest.json"} != set(table):
        raise InputError("The evidence packet has undeclared files.")
    return table


@dataclass(frozen=True)
class CheckedPacket:
    manifest: dict
    reading: dict
    files: dict
    source_verified: list

    def summary(self):
        return {
            "kind": "received",
            "state": "verified",
            "packet_format": PACKET_FORMAT,
            "original_survey": self.manifest["pipe"]["title"],
            "reading_title": self.reading["title"],
            "matched_files": len(self.files),
            "confirmed_source_bytes": len(self.source_verified),
            "operation": self.reading["operation"],
            "originals_included": self.manifest["originals_included"],
            "synthetic": self.manifest["pipe"]["synthetic"],
            "reading_id_received": self.reading["id"],
            "source_names": [entry["title"] for entry in self.reading["sources"]],
        }


def _source_from_packet(entry, source_index, files, pipe):
    source = mapping(entry.get("source"), "Source record")
    original = mapping(source.get("original"), "Original photograph identity")
    mime = original.get("mime")
    name = text_value(original.get("name"), "Original photograph file name", 160)
    original_path = f"originals/{source_index:02d}-wall{filename_suffix(mime)}"
    data = files.get(original_path)
    if data is None or sha256(data).hexdigest() != _hash(original.get("sha256")):
        raise InputError(f"The original photo for source {source_index} does not match the receipt.")
    paired = None
    mask = source.get("independent_mask")
    if mask is not None:
        mask = mapping(mask, "Support mask identity")
        mask_path = f"originals/{source_index:02d}-support{filename_suffix(mask.get('mime'))}"
        paired = files.get(mask_path)
        if paired is None or sha256(paired).hexdigest() != _hash(mask.get("sha256")):
            raise InputError(f"The independent support image for source {source_index} does not match the receipt.")
    restored = prepare_import(data, name, paired, mask.get("name") if mask else None)
    if restored.working.key != source["working"]["sha256"]:
        raise InputError("The saved source and independent mask do not recreate the recorded working raster.")
    if source.get("support") != restored.counts:
        raise InputError("The recreated evidence support disagrees with the recorded counts.")
    geometry = mapping(entry.get("geometry"), "Source placement")
    verified_geo = Capture.parse(geometry, pipe, synthetic=geometry.get("synthetic") is True)
    metadata = {"geometry": verified_geo.as_dict(), "source": restored.details(), "id": entry["id"]}
    place = Placement.from_item(metadata, pipe.as_dict())
    return Source(metadata, decode_working(restored.working.raw, place.axial_mm_per_px, place.arc_mm_per_px), place)


def replay_source(checked, raw):
    body = mapping(raw, "Original point request")
    index = integer(body.get("source_index"), "Source order", 1, len(checked.reading["sources"]))
    if not checked.manifest["originals_included"]:
        raise InputError("This packet does not include original photographs for independent readback.")
    entry = checked.reading["sources"][index - 1]
    pipe = Pipe.parse(checked.manifest["pipe"], synthetic=checked.manifest["pipe"]["synthetic"])
    source = _source_from_packet(entry, index, checked.files, pipe)
    source.item["geometry"]["synthetic"] = source.item["geometry"]["synthetic"] or pipe.synthetic
    return point_read(source, body)


def _verify_reading(manifest, files):
    if "reading.json" not in files or len(files["reading.json"]) > READING_LIMIT:
        raise InputError("One readable measurement receipt is required.")
    reading = _json(files["reading.json"], "Reading")
    record_id(reading.get("id"), "reading")
    text_value(reading.get("title"), "Reading title", 150)
    text_value(reading.get("operation"), "Operation", 80)
    if reading["id"] != manifest.get("reading_id") or reading["operation"] != manifest.get("operation"):
        raise InputError("The measurement identity disagrees with the packet manifest.")
    raw_pipe = mapping(manifest.get("pipe"), "Original pipe")
    if not isinstance(raw_pipe.get("synthetic"), bool) or not isinstance(manifest.get("originals_included"), bool):
        raise InputError("The source identity has invalid training or inclusion flags.")
    pipe = Pipe.parse(raw_pipe, synthetic=raw_pipe["synthetic"])
    sources = sequence(reading.get("sources"), "Source photos", 1, 48)
    if len(sources) != manifest.get("source_count"):
        raise InputError("The measurement and packet list different source counts.")
    mappings = mapping(reading.get("attachments"), "Measurement files")
    for name, descriptor in mappings.items():
        key = _path("results/" + name)
        if key not in files or sha256(files[key]).hexdigest() != _hash(descriptor.get("sha256")):
            raise InputError("A reading attachment differs from its recorded checksum.")
        if name == "planes.npz":
            arrays_in(files[key])
    verified = []
    seen_ids = set()
    for i, entry in enumerate(sources, 1):
        entry = mapping(entry, "Source photo")
        source_id = record_id(entry.get("id"), "source photograph")
        if source_id in seen_ids:
            raise InputError("The same source is listed twice in this result.")
        seen_ids.add(source_id)
        text_value(entry.get("title"), "Source title", 96)
        if manifest["originals_included"]:
            _source_from_packet(entry, i, files, pipe)
            verified.append(source_id)
    return CheckedPacket(manifest, reading, files, verified)


def verify(data):
    if not 0 < len(data) <= PACKET_INPUT_LIMIT:
        raise InputError("Choose a nonempty ConduitSurvey ZIP no larger than 46 MiB.")
    try:
        with ZipFile(BytesIO(data)) as archive:
            names = _inventory(archive)
            manifest = _json(archive.read("manifest.json"), "Manifest")
            if manifest.get("format") != PACKET_FORMAT:
                raise InputError("Choose a ConduitSurvey inspection ZIP.")
            expected = _declared(manifest, names)
            files = {}
            for name, checksum in expected.items():
                content = archive.read(name)
                if sha256(content).hexdigest() != checksum:
                    raise InputError(f"The checksum for {name} does not match the original receipt.")
                files[name] = content
        return _verify_reading(manifest, files)
    except (BadZipFile, RuntimeError, NotImplementedError, KeyError, TypeError, OSError) as exc:
        raise InputError("The inspection ZIP could not be read completely.") from exc
