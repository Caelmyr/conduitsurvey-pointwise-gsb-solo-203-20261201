"""Build the recorded-work and photo-coverage sheet for an inspection run."""

from collections import Counter
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from PIL import Image, ImageDraw

from .artifacts import Sheet, format_value, table_csv
from .geometry import Window, clock_label
from .imaging.values import InputError, rounded
from .wallmap import field, gap_span


@dataclass(frozen=True)
class Rows:
    photograph: list
    spans: list
    readings: list
    warnings: list


def capture_inputs(desk, pipe, run):
    matches = [row for row in pipe["captures"] if row["run_id"] == run["id"]]
    matches.sort(key=lambda row: (row["geometry"]["captured_at"], row["id"]))
    return [desk.load_source(pipe, capture) for capture in matches]


def physical_record(source):
    geo = source.item["geometry"]
    raw = source.item["source"]
    placement = source.placement
    measured = raw["support"]["measured"]
    total = raw["support"]["total"]
    return {
        "source": source.name,
        "capture_id": source.id,
        "captured_at": geo["captured_at"],
        "role": geo["role"],
        "station_mm": geo["station_mm"],
        "starts_mm": rounded(placement.start, 4),
        "ends_mm": rounded(placement.end, 4),
        "centre_clock": clock_label(geo["clock_deg"]),
        "arc_deg": geo["arc_deg"],
        "visible_pixels": measured,
        "missing_pixels": total - measured,
        "visible_percent": rounded(100 * measured / total, 3),
        "axial_pitch_mm": rounded(placement.axial_mm_per_px, 6),
        "clock_pitch_mm": rounded(placement.arc_mm_per_px, 6),
        "original_sha256": raw["original"]["sha256"],
    }


def coverage_window(sources):
    begin = min(s.placement.start for s in sources)
    end = max(s.placement.end for s in sources)
    width = min(540, max(3, int(np.ceil((end - begin) / 2))))
    return Window(begin, end, 0, 360, width, 72)


def coverage_summary(pipe, wall):
    if not wall:
        return [], None, {}, None
    geometry = coverage_window(wall)
    grid = field(geometry, wall)
    any_seen = grid.valid.any(axis=0)
    complete = grid.valid.all(axis=0)
    positions = np.where(complete, "full ring", np.where(any_seen, "partial ring", "no wall photo"))
    bands = gap_span(positions, np.full(geometry.width, geometry.pitch_mm), geometry.start)
    rows = [{
        "status": name, "from_mm": rounded(start, 4), "to_mm": rounded(stop, 4),
        "length_mm": rounded(stop - start, 4), "positions": count,
    } for name, start, stop, count in bands]
    area = geometry.area(pipe["diameter_mm"])
    summary = {
        "wall_start_mm": rounded(geometry.start, 4), "wall_end_mm": rounded(geometry.end, 4),
        "nominal_window_area_mm2": rounded(grid.valid.size * area, 4),
        "visible_window_area_mm2": rounded(grid.valid.sum() * area, 4),
        "window_visible_percent": rounded(100 * grid.valid.mean(), 4),
        "station_pitch_mm": rounded(geometry.pitch_mm, 6), "angle_pitch_deg": geometry.pitch_deg,
        "whole_wall_ring_stations": int(complete.sum()),
        "no_wall_photo_stations": int((~any_seen).sum()),
    }
    return rows, geometry.summary(), summary, _coverage_picture(grid)


def _coverage_picture(grid):
    palette = np.array([(41, 55, 61), (95, 179, 167), (236, 173, 98)], dtype=np.uint8)
    plot = Image.fromarray(palette[np.minimum(grid.count, 2)]).resize((850, 262), Image.Resampling.NEAREST)
    image = Image.new("RGB", (945, 325), (249, 252, 248))
    image.paste(plot, (68, 16))
    pen = ImageDraw.Draw(image)
    for i, clock in enumerate(("12:00", "3:00", "6:00", "9:00", "12:00")):
        y = 16 + i * 262 / 4
        pen.line(((61, y), (67, y)), fill=(63, 96, 92))
        pen.text((17, y - 5), clock, fill=(63, 96, 92))
    for i in range(5):
        u = i / 4
        x = 68 + 850 * u
        distance = grid.window.start + (grid.window.end - grid.window.start) * u
        pen.line(((x, 279), (x, 287)), fill=(63, 96, 92))
        pen.text((min(x - 14, 891), 291), f"{distance:.1f}", fill=(63, 96, 92))
    pen.text((65, 308), "Station from datum (mm)", fill=(63, 96, 92))
    return image


def issue_state(pdf, reading_rows):
    for row in reading_rows:
        pdf.write(row["reading"], 23, bold=True)
        pdf.write(
            f"{row['operation']}  ·  {row['decision']}  ·  {row['originals_in_run']} source photos from this run",
            20,
        )


def reading_summary(pipe, run_id):
    receipts = {}
    for pack in pipe["receipts"]:
        if pack.get("reading_id") and pack["kind"] == "issued":
            receipts.setdefault(pack["reading_id"], []).append(pack)
    captures = {s["id"] for s in pipe["captures"] if s["run_id"] == run_id}
    results = []
    for row in pipe["readings"]:
        if run_id not in row["run_ids"]:
            continue
        packets = receipts.get(row["id"], [])
        results.append({
            "reading_id": row["id"], "reading": row["title"], "operation": row["operation"],
            "decision": row["decision"], "saved": row["created_at"],
            "originals_in_run": sum(t in captures for t in row["capture_ids"]),
            "includes_other_runs": len(row["run_ids"]) > 1,
            "issued_packets": len(packets),
            "last_packet_includes_originals": packets[-1]["originals_included"] if packets else None,
        })
    return results


def observed_warnings(run, photos, readings):
    warnings = []
    if not photos:
        return ["This run has no source photographs."]
    for before, after in zip(photos[:-1], photos[1:], strict=True):
        stamp0 = datetime.fromisoformat(before["captured_at"])
        stamp1 = datetime.fromisoformat(after["captured_at"])
        if stamp0 == stamp1:
            warnings.append(f"{before['source']} and {after['source']} have the same recorded time.")
        interval = after["station_mm"] - before["station_mm"]
        if run["direction"] == "with-station" and interval < 0:
            warnings.append(f"{after['source']} moves back from the prior station.")
        if run["direction"] == "against-station" and interval > 0:
            warnings.append(f"{after['source']} moves up from the prior station.")
    under = sum(row["missing_pixels"] > 0 for row in photos)
    if under:
        warnings.append(f"{under} source photographs contain unmeasured pixels.")
    if not readings:
        warnings.append("No saved readings refer to this run.")
    elif any(row["decision"] == "unreviewed" for row in readings):
        warnings.append("Some saved readings still await a recorded decision.")
    return warnings


@dataclass
class RunReport:
    run: dict
    pipe: dict
    rows: Rows
    coverage: dict
    geometry: dict | None
    illustration: object

    def public(self):
        state = Counter(row["decision"] for row in self.rows.readings)
        return {
            "run": self.run,
            "survey": {"title": self.pipe["title"], "asset_code": self.pipe["asset_code"],
                       "datum": self.pipe["datum"], "synthetic": self.pipe["synthetic"]},
            "summary": {
                "source_photographs": len(self.rows.photograph), "saved_readings": len(self.rows.readings),
                "confirmed_readings": state["confirmed"], "unreviewed_readings": state["unreviewed"],
                "revisit_readings": state["needs-revisit"], **self.coverage,
            },
            "source_rows": self.rows.photograph,
            "station_intervals": self.rows.spans,
            "saved_items": self.rows.readings,
            "warnings": self.rows.warnings,
            "wall_window": self.geometry,
        }

    def csv(self):
        if not self.rows.photograph:
            raise InputError("There are no source rows to export for this run.")
        data = table_csv(tuple(self.rows.photograph[0]), self.rows.photograph)
        from .intake import Asset
        return Asset("run-source-ledger.csv", data.mime, data.raw)

    def pdf(self):
        page = Sheet()
        page.write("ConduitSurvey", 23, (57, 108, 107), bold=True)
        page.write(self.pipe["title"], 39, bold=True)
        page.write(f"{self.pipe['asset_code']}  ·  {self.pipe['datum']}", 24)
        page.write(self.run["title"], 30, bold=True)
        page.write(f"{self.run['started_at']}  ·  {self.run['direction']}", 20)
        if self.pipe["synthetic"]:
            page.write("Synthetic training material", 19, (150, 91, 43), bold=True)
        if self.run["note"]:
            page.write(self.run["note"], 21)
        if self.illustration is not None:
            page.visual(self.illustration.copy())
            page.write("Ink: unseen · teal: one source · amber: repeat view", 18)
            for key in ("wall_start_mm", "wall_end_mm", "window_visible_percent"):
                page.write(f"{key.replace('_', ' ').capitalize()}: {format_value(self.coverage[key])}", 20)
        for note in self.rows.warnings:
            page.write(note, 20, (129, 84, 48))
        page.line()
        page.write("Source evidence", 29, bold=True)
        for row in self.rows.photograph:
            page.write(row["source"], 23, bold=True)
            page.write(f"{row['station_mm']} mm · {row['centre_clock']} · {row['visible_percent']}% measured", 19)
            page.write("SHA-256 " + row["original_sha256"], 17)
        if self.rows.readings:
            page.line()
            page.write("Saved observations", 29, bold=True)
            issue_state(page, self.rows.readings)
        return page.finish()


def make_report(desk, pipe_id, run_id):
    pipe = desk.survey(pipe_id)
    run = next((item for item in pipe["runs"] if item["id"] == run_id), None)
    if run is None:
        raise InputError("Choose a run in the current survey.")
    sources = capture_inputs(desk, pipe, run)
    captures = [physical_record(s) for s in sources]
    wall = [s for s in sources if s.item["geometry"]["role"] == "wall"]
    spans, geometry, coverage, image = coverage_summary(pipe, wall)
    readings = reading_summary(pipe, run_id)
    return RunReport(run, pipe, Rows(captures, spans, readings, observed_warnings(run, captures, readings)),
                     coverage, geometry, image)
