"""Transfer a set of calibrated original captures to a detached survey library entry."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from zipfile import BadZipFile, ZipFile

from .imaging.values import InputError, boolean, mapping, now_iso, record_id, sequence, text_value
from .intake import Asset, prepare_import
from .packets import PACKET_EXPANDED_LIMIT, PACKET_INPUT_LIMIT, _declared, _hash, _inventory, _json, described, filename_suffix, write_zip
from .store import json_asset
from .survey import Capture, Marker, Pipe, Run

FORMAT = "conduit-survey-fieldkit/1"


@dataclass(frozen=True)
class TransferCapture:
    old_id: str
    item: Capture
    imported: object
    markers: tuple

    def original(self):
        return self.imported.original.key


@dataclass(frozen=True)
class TransferRun:
    old_id: str
    run: Run
    captures: tuple


@dataclass(frozen=True)
class FieldKit:
    survey: Pipe
    runs: tuple
    issued_at: str

    def summary(self):
        captures = [shot for group in self.runs for shot in group.captures]
        marks = [marker for shot in captures for marker in shot.markers]
        return {
            "run_count": len(self.runs),
            "capture_count": len(captures),
            "marker_count": len(marks),
            "sources": [{"capture": shot.item.title, "sha256": shot.original(),
                         "support": shot.imported.counts, "station_mm": shot.item.station_mm} for shot in captures],
            "training": self.survey.synthetic,
        }


def _run_snapshot(run):
    return {key: run[key] for key in ("id", "title", "direction", "started_at", "access", "note")}


def export_kit(library, pipe, run_ids):
    if not run_ids:
        runs = pipe["runs"]
    else:
        available = {item["id"]: item for item in pipe["runs"]}
        selected = sequence(run_ids, "Inspection runs", 1, 12)
        if len(set(selected)) != len(selected):
            raise InputError("Select each run once.")
        runs = []
        for key in selected:
            record_id(key, "inspection run")
            if key not in available:
                raise InputError("A selected run is not available in this survey.")
            runs.append(available[key])
    if not runs:
        raise InputError("Create at least one run before building a field kit.")
    diary = []
    assets = {}
    purposes = {}
    marks = {}
    index = 0
    for marker in pipe["markers"]:
        marks.setdefault(marker["capture_id"], []).append(marker)
    for run in runs:
        group = _run_snapshot(run)
        group["captures"] = []
        for photo in pipe["captures"]:
            if photo["run_id"] != run["id"]:
                continue
            index += 1
            stem = f"source/{index:02d}"
            info = photo["source"]["original"]
            path = f"{stem}-wall{filename_suffix(info['mime'])}"
            assets[path] = library.asset(info["sha256"], filename=info["name"])
            purposes[path] = "unaltered original camera image"
            mask = photo["source"]["independent_mask"]
            support = None
            if mask:
                support = f"{stem}-support{filename_suffix(mask['mime'])}"
                assets[support] = library.asset(mask["sha256"], filename=mask["name"])
                purposes[support] = "independent camera support"
            group["captures"].append({
                "id": photo["id"], "geometry": photo["geometry"],
                "original_path": path, "support_path": support, "source": photo["source"],
                "markers": marks.get(photo["id"], []),
            })
        diary.append(group)
    if index == 0:
        raise InputError("A field kit needs at least one capture.")
    declared = {k: pipe[k] for k in ("title", "asset_code", "length_mm", "diameter_mm",
                                     "datum", "operator", "notes", "synthetic")}
    log = json_asset("captures.json", {"survey": declared, "runs": diary})
    assets["captures.json"] = log
    purposes["captures.json"] = "source coordinates, visit times and field markers"
    total = sum(len(asset.raw) for asset in assets.values())
    if len(assets) > 90 or total > PACKET_EXPANDED_LIMIT - 300000:
        raise InputError("Pick fewer runs to fit the field kit size and member limits.")
    manifest = {
        "format": FORMAT, "survey_title": pipe["title"], "snapshot_revision": pipe["revision"],
        "issued_at": now_iso(), "members": described(assets, purposes),
    }
    packed = write_zip({"manifest.json": json_asset("manifest.json", manifest), **assets})
    return Asset("conduit-field-kit.zip", packed.mime, packed.raw)


def _capture(raw, files, pipe, used, seen):
    item = mapping(raw, "Capture record")
    key = record_id(item.get("id"), "capture")
    if key in seen:
        raise InputError("A capture appears more than once in the field kit.")
    seen.add(key)
    source = mapping(item.get("source"), "Capture source")
    geo = mapping(item.get("geometry"), "Camera placement")
    original = mapping(source.get("original"), "Original identity")
    image_path = item.get("original_path")
    if image_path not in files or image_path in used or not image_path.startswith("source/"):
        raise InputError("An original camera image is missing or assigned to two records.")
    used.add(image_path)
    raw_photo = files[image_path]
    if sha256(raw_photo).hexdigest() != _hash(original.get("sha256")):
        raise InputError("A source has a different original digest than declared.")
    mask_path = item.get("support_path")
    mask = source.get("independent_mask")
    raw_mask = None
    if mask_path or mask:
        if mask_path not in files or mask_path in used or not mask_path.startswith("source/") or not mask:
            raise InputError("The original support mask is missing or reused.")
        used.add(mask_path)
        mask = mapping(mask, "Independent support source")
        raw_mask = files[mask_path]
        if sha256(raw_mask).hexdigest() != _hash(mask.get("sha256")):
            raise InputError("A source has a different support digest than declared.")
    image = prepare_import(raw_photo, original.get("name"), raw_mask, mask.get("name") if mask else None)
    if image.counts != source.get("support") or image.working.key != source.get("working", {}).get("sha256"):
        raise InputError("The original samples do not recreate the declared native working plane.")
    capture = Capture.parse(geo, pipe, synthetic=boolean(geo.get("synthetic"), "Synthetic capture status"))
    shape = (image.height, image.width)
    marks = sequence(item.get("markers", []), "Original markers", 0, 150)
    return TransferCapture(key, capture, image, tuple(Marker.parse(marker, shape) for marker in marks))


def _parse_kit(manifest, files):
    if "captures.json" not in files or len(files["captures.json"]) > 2000000:
        raise InputError("The field kit needs one readable captures.json.")
    contents = _json(files["captures.json"], "Capture diary")
    raw = mapping(contents.get("survey"), "Survey definition")
    pipe = Pipe.parse(raw, synthetic=boolean(raw.get("synthetic"), "Synthetic survey status"))
    runs = sequence(contents.get("runs"), "Inspection runs", 1, 12)
    entries = []
    seen_runs = set()
    seen_captures = set()
    used = {"captures.json"}
    for raw_run in runs:
        item = mapping(raw_run, "Run record")
        key = record_id(item.get("id"), "inspection run")
        if key in seen_runs:
            raise InputError("The same run appears twice in the field kit.")
        seen_runs.add(key)
        captures = sequence(item.get("captures"), "Run photographs", 0, 48)
        scans = tuple(_capture(capture, files, pipe, used, seen_captures) for capture in captures)
        entries.append(TransferRun(key, Run.parse(item), scans))
    if not 0 < len(seen_captures) <= 48 or used != set(files):
        raise InputError("The sources in the packet do not match the capture diary.")
    return FieldKit(pipe, tuple(entries), text_value(manifest.get("issued_at"), "Issue time", 80))


def load_kit(content):
    if not 0 < len(content) <= PACKET_INPUT_LIMIT:
        raise InputError("Choose a nonempty field kit no larger than 46 MiB.")
    try:
        with ZipFile(BytesIO(content)) as archive:
            items = _inventory(archive)
            manifest = _json(archive.read("manifest.json"), "Field kit manifest")
            if manifest.get("format") != FORMAT:
                raise InputError("Choose a ConduitSurvey field kit ZIP.")
            declared = _declared(manifest, items)
            files = {}
            for path, checksum in declared.items():
                data = archive.read(path)
                if sha256(data).hexdigest() != checksum:
                    raise InputError(f"{path} does not match its recorded checksum.")
                files[path] = data
        return _parse_kit(manifest, files)
    except (BadZipFile, RuntimeError, TypeError, KeyError, OSError) as exc:
        raise InputError("The field kit could not be read completely.") from exc
