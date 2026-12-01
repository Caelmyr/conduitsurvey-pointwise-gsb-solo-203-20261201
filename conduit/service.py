"""Orchestrate normal source reads, current edits, and immutable result replay."""

import numpy as np

from . import cells, fieldkit, measure, packets, trace_compare, wallmap
from .artifacts import arrays_in, result_assets, review_pdf, verify_attachments
from .celldemo import CELL_DEMO_LABEL, built_in_cell_demo
from .demo import DEMO_LABEL, built_in
from .geometry import Placement
from .imaging.render import inspection_view, png_bytes
from .imaging.values import InputError, boolean, integer, mapping, now_iso, text_value, value_range
from .intake import Asset, decode_working, prepare_import, upload_bytes
from .operations import lookup, request_data
from .result import Source, Workspace, to_json
from .store import Missing, RevisionConflict, json_text
from .survey import Capture, Marker, Pipe, Run, asset_name, expected_revision


class Desk:
    def __init__(self, library):
        self.library = library

    def available(self):
        return self.library.pipes()

    def demo(self):
        pipe, prepared = built_in()
        key, created = self.library.create_demo(DEMO_LABEL, pipe, prepared)
        return {"survey": self.library.get_pipe(key), "new": created}

    def cell_demo(self):
        pipe, prepared = built_in_cell_demo()
        key, created = self.library.create_demo(CELL_DEMO_LABEL, pipe, prepared)
        return {"survey": self.library.get_pipe(key), "new": created}

    def survey(self, pipe):
        return self.library.get_pipe(pipe)

    def create(self, raw):
        return self.library.create_pipe(Pipe.parse(raw))

    def note(self, pipe, raw):
        data = mapping(raw, "Survey notes")
        note = text_value(data.get("notes", ""), "Survey notes", 1800, required=False)
        return {"revision": self.library.update_pipe_notes(pipe, expected_revision(data), note)}

    def new_run(self, pipe, raw):
        item, version = self.library.create_run(pipe, expected_revision(raw), Run.parse(raw))
        return {"run": item, "revision": version}

    def add_capture(self, pipe_id, run_id, raw, image, mask, *, synthetic=False):
        pipe = self.library.get_pipe(pipe_id)
        geometry = Capture.parse(raw, Pipe.parse(pipe), synthetic=synthetic)
        input_asset = prepare_import(image.stream, image.filename, mask.stream if mask else None,
                                     mask.filename if mask else None)
        saved, version = self.library.create_capture(pipe_id, expected_revision(raw), run_id, geometry, input_asset)
        return {"capture": saved, "revision": version}

    def load_source(self, pipe, item):
        place = Placement.from_item(item, pipe)
        data = self.library.asset(item["source"]["working"]["sha256"]).raw
        raster = decode_working(data, place.axial_mm_per_px, place.arc_mm_per_px)
        if raster.shape != (place.height, place.width):
            raise OSError("The saved camera dimensions do not match the working plane.")
        return Source(item, raster, place)

    def capture(self, pipe_id, capture_id):
        pipe = self.library.get_pipe(pipe_id)
        entry = self.library.capture(pipe_id, capture_id)
        return self.load_source(pipe, entry)

    def native(self, pipe_id, shot, data):
        return measure.point_read(self.capture(pipe_id, shot), mapping(data, "Source point"))

    def capture_image(self, pipe_id, shot, layer):
        source = self.capture(pipe_id, shot)
        image, _ = inspection_view(source.detector, layer, {})
        return Asset(layer + ".png", "image/png", png_bytes(image))

    def capture_file(self, pipe_id, shot, kind):
        item = self.library.capture(pipe_id, shot)
        paths = {"original": "original", "support": "independent_mask", "working": "working"}
        if kind not in paths or not item["source"][paths[kind]]:
            raise Missing("That original or support file is unavailable.")
        asset = item["source"][paths[kind]]
        return self.library.asset(asset["sha256"], filename=asset["name"])

    def marker(self, pipe_id, shot, raw):
        item = self.library.capture(pipe_id, shot)
        shape = (item["source"]["height"], item["source"]["width"])
        marker = Marker.parse(raw, shape)
        saved, revision = self.library.add_marker(pipe_id, expected_revision(raw), shot, marker.as_dict())
        return {"marker": saved, "revision": revision}

    @staticmethod
    def defaults(tool, sources, args):
        src = sources[0]
        width, height = src.placement.width, src.placement.height
        if tool.input_kind in ("polygon", "markers-polygon", "reference-edge"):
            default_points = [[1, 1], [width - 2, 1], [width - 2, height - 2], [1, height - 2]]
            args.setdefault("points", default_points)
        if tool.input_kind == "trace":
            args.setdefault("trace", [[1, height // 2], [width - 2, height // 2]])
        if tool.input_kind == "reference-edge":
            args.setdefault("markers", [[width * .54, height * .27], [width * .57, height * .73]])
        return args

    def context(self, pipe, tool, capture_ids, run_id, params, *, frozen=False):
        captures = {item["id"]: item for item in pipe["captures"]}
        runs = {run["id"]: run for run in pipe["runs"]}
        if not capture_ids and run_id:
            if run_id not in runs:
                raise Missing("The requested run is unavailable.")
            capture_ids = [item["id"] for item in captures.values()
                           if item["run_id"] == run_id and item["geometry"]["role"] == "wall"]
        sources = []
        chosen_runs = {}
        for key in capture_ids:
            if key not in captures:
                raise Missing("A source photograph is outside this survey.")
            item = captures[key]
            sources.append(self.load_source(pipe, item))
            key = item["run_id"]
            chosen_runs[key] = runs[key]
        if not sources:
            raise InputError("The selected run has no available wall photographs.")
        if not frozen:
            params = self.defaults(tool, sources, params)
        if tool.key == "source-marks" and not frozen:
            params["marker_snapshot"] = [m for m in pipe["markers"] if m["capture_id"] == sources[0].id]
        return Workspace(pipe, sources, list(chosen_runs.values()), params)

    def measure(self, pipe_id, raw):
        tool, sources, run, args = request_data(raw)
        pipe = self.library.get_pipe(pipe_id)
        grid_id = args.get("cell_grid_reading_id")
        if tool.key == "repeat-cell-darkening" and grid_id:
            result = self._saved_grid_darkening(pipe, grid_id, sources, args)
            loaded_sources = [self.capture(pipe_id, key) for key in sources]
            ctx = Workspace(pipe, loaded_sources, [], args)
            return pipe, ctx, tool, result
        ctx = self.context(pipe, tool, sources, run, args)
        result = tool.function(ctx)
        return pipe, ctx, tool, result

    def _saved_grid_darkening(self, pipe, grid_id, captures, args):
        grid_reading = self.library.reading(pipe["id"], grid_id)
        band, layout = cells.band_layout_from_reading(grid_reading)
        sources = [
            item if isinstance(item, Source) else self.capture(pipe["id"], item)
            for item in captures
        ]
        loaded = {item.id: item for item in sources}
        old_capture_ids = [row["id"] for row in grid_reading["sources"]]
        missing = [key for key in old_capture_ids if key not in loaded]
        if missing:
            raise InputError("Select every old witness photograph named by the saved cell grid.")
        old_sources = [loaded[key] for key in old_capture_ids]
        new_id = args.get("new_capture_id") or sources[-1].id
        if new_id in old_capture_ids:
            raise InputError("The new calibrated photograph must not be one of the old grid witnesses.")
        new_source = loaded.get(new_id)
        if new_source is None:
            raise InputError("Select the new calibrated photograph as one of the captures.")
        threshold = value_range(args.get("dark_threshold", cells.DARK_THRESHOLD),
                                "Linear dark threshold", .001, 1)
        ctx = Workspace(pipe, [*old_sources, new_source], [], args)
        return cells.darkening_reading(
            ctx, grid_band=band, grid_layout=layout, old_sources=old_sources, threshold=threshold,
            grid_title=grid_reading["title"], grid_reading_id=grid_id,
        )

    @staticmethod
    def visual(result):
        if result.drawing is None:
            raise Missing("There is no image for this measurement.")
        return Asset("observation.png", "image/png", png_bytes(result.drawing))

    def preview(self, pipe_id, raw):
        pipe, ctx, tool, result = self.measure(pipe_id, raw)
        return {
            **result.public(), "operation": tool.key, "source_revision": pipe["revision"],
            "captures": [s.receipt() for s in ctx.sources], "runs": ctx.runs,
            "has_visual": result.drawing is not None,
        }

    def save(self, pipe_id, raw):
        expected = expected_revision(raw)
        pipe, ctx, tool, result = self.measure(pipe_id, raw)
        if pipe["revision"] != expected:
            raise RevisionConflict(pipe["revision"])
        assets = result_assets(result)
        title = text_value(raw.get("title") or result.title, "Reading name", 115)
        record = {
            **result.public(table_limit=256),
            "title": title,
            "operation_title": result.title,
            "operation": tool.key,
            "source_revision": expected,
            "created_at": now_iso(),
            "capture_ids": [source.id for source in ctx.sources],
            "sources": [source.receipt() for source in ctx.sources],
            "run_ids": [run["id"] for run in ctx.runs],
            "run_snapshots": ctx.runs,
            "args": to_json(ctx.args),
            "attachments": {asset.name: asset.info() for asset in assets},
        }
        saved, revision = self.library.add_reading(pipe_id, expected, record, assets)
        saved["decisions"] = []
        return {"reading": saved, "revision": revision}

    def reading(self, pipe, key):
        return self.library.reading(pipe, key)

    def reading_file(self, pipe, key, name):
        reading = self.reading(pipe, key)
        if name == "review-sheet.pdf":
            image = self._reading_drawing(reading)
            loaded = self.library.get_pipe(pipe)
            return review_pdf(loaded, reading, image)
        descriptor = reading["attachments"].get(name)
        if descriptor is None:
            raise Missing("The reading does not have that attachment.")
        return self.library.asset(descriptor["sha256"], filename=descriptor["name"])

    def _reading_drawing(self, reading):
        descriptor = reading["attachments"].get("observation.png")
        return self.library.asset(descriptor["sha256"]).raw if descriptor else None

    def attachment_check(self, pipe, key):
        return verify_attachments(self.reading(pipe, key), self.library)

    def replay(self, pipe_id, key):
        reading = self.reading(pipe_id, key)
        pipe = self.library.get_pipe(pipe_id)
        tool = lookup(reading["operation"])
        grid_id = reading["args"].get("cell_grid_reading_id")
        if tool.key == "repeat-cell-darkening" and grid_id:
            sources = [self.capture(pipe_id, capture_id) for capture_id in reading["capture_ids"]]
            result = self._saved_grid_darkening(pipe, grid_id, sources, reading["args"])
        else:
            ctx = self.context(pipe, tool, reading["capture_ids"], None, reading["args"], frozen=True)
            result = tool.function(ctx)
        new = result.public(table_limit=256)
        checks = {}
        for field in ("summary", "rows", "coordinates", "extra"):
            checks[field] = json_text(reading[field]) == json_text(new[field])
        descriptor = reading["attachments"].get("observation.png")
        if descriptor:
            checks["drawing"] = self.visual(result).key == descriptor["sha256"]
        return {
            "matched": all(checks.values()), "verified": checks,
            "reading_id": key, "source_revision": reading["source_revision"],
            "current_revision": pipe["revision"], "sources": reading["capture_ids"],
        }

    def reading_probe(self, pipe_id, key, raw):
        reading = self.reading(pipe_id, key)
        fields = mapping(raw, "Point witness")
        info = reading["coordinates"]
        if info.get("kind") in ("cell-grid", "cell-darkening"):
            asset = self.reading_file(pipe_id, key, "planes.npz")
            return cells.cell_witness(reading, arrays_in(asset.raw), fields)
        if info.get("kind") == "pipe-wall":
            asset = self.reading_file(pipe_id, key, "planes.npz")
            return wallmap.point_witness(reading, arrays_in(asset.raw), fields)
        if info.get("kind") == "trace-comparison":
            asset = self.reading_file(pipe_id, key, "planes.npz")
            arrays = arrays_in(asset.raw)
            return trace_compare.sample_witness(reading, arrays, fields,
                                                lambda shot, p: self.native(pipe_id, shot, p))
        main = info.get("capture_id")
        if main is None:
            raise InputError("This reading has no source point coordinate system.")
        if info.get("kind") == "crop":
            x = integer(fields.get("x"), "Crop column", 0, info["width"] - 1)
            y = integer(fields.get("y"), "Crop row", 0, info["height"] - 1)
            return self.native(pipe_id, main, {"x": x + info["left"], "y": y + info["top"]})
        point = self.native(pipe_id, main, fields)
        other = info.get("mapped_second")
        if other is None:
            return point
        x = float(fields["x"])
        y = float(fields["y"])
        mapped = np.linalg.solve(np.asarray(info["second_to_first"], dtype=float), np.array([x, y, 1]))
        if abs(mapped[2]) < 1e-8:
            return {"primary": point, "secondary": None, "reason": "Point cannot be mapped to second photo."}
        px, py = np.rint(mapped[:2] / mapped[2]).astype(int)
        src = self.capture(pipe_id, other)
        if not (0 <= px < src.placement.width and 0 <= py < src.placement.height):
            return {"primary": point, "secondary": None, "reason": "Second photo has no image at this point."}
        return {"primary": point, "secondary": measure.point_read(src, {"x": px, "y": py})}

    def decision(self, pipe, key, raw):
        fields = mapping(raw, "Review decision")
        item, rev = self.library.add_decision(pipe, expected_revision(fields), key, fields)
        return {"decision": item, "revision": rev}

    def issue(self, pipe_id, key, raw):
        fields = mapping(raw, "Evidence issue")
        includes = boolean(fields.get("include_originals", True), "Include originals")
        pipe = self.library.get_pipe(pipe_id)
        reading = self.reading(pipe_id, key)
        archive, manifest = packets.issue(self.library, pipe, reading, includes)
        sources = reading["sources"]
        entry = {
            "kind": "issued", "state": "issued", "reading_title": reading["title"],
            "operation": reading["operation"], "matched_files": len(manifest["members"]),
            "originals_included": includes, "source_count": len(sources),
            "source_names": [entry["title"] for entry in sources], "synthetic": pipe["synthetic"],
        }
        item, revision = self.library.save_receipt(pipe_id, expected_revision(fields), entry, archive, key)
        return {"receipt": item, "revision": revision}

    def receive(self, pipe_id, raw, file):
        fields = mapping(raw, "Received archive")
        content = upload_bytes(file.stream, "inspection ZIP", packets.PACKET_INPUT_LIMIT)
        checked = packets.verify(content)
        filename = asset_name(file.filename, "received.zip")
        asset = Asset(filename, "application/zip", content)
        item, revision = self.library.save_receipt(pipe_id, expected_revision(fields), checked.summary(), asset)
        return {"receipt": item, "revision": revision}

    def export_kit(self, pipe_id, raw):
        config = mapping(raw, "Field kit request")
        pipe = self.library.get_pipe(pipe_id)
        return fieldkit.export_kit(self.library, pipe, config.get("run_ids"))

    def import_kit(self, upload):
        data = upload_bytes(upload.stream, "field kit ZIP", packets.PACKET_INPUT_LIMIT)
        kit = fieldkit.load_kit(data)
        return {"survey": self.library.import_kit(kit), "check": kit.summary()}

    def receipt(self, pipe, key):
        return self.library.receipt(pipe, key)

    def receipt_file(self, pipe, key):
        item = self.receipt(pipe, key)
        return self.library.asset(item["file"]["sha256"], filename=item["file"]["name"])

    def receipt_probe(self, pipe, key, raw):
        asset = self.receipt_file(pipe, key)
        return packets.replay_source(packets.verify(asset.raw), raw)
