"""Equal-size wall cell registry built from real source-pixel rectangles.

A detector pixel is treated as the physical rectangle running from its half-pixel
edge to the opposite half-pixel edge. Rectangles are projected with the separate
axial and clock scales of each capture, clipped to the registered wall band, and
unioned on an exact elementary plane so overlapping photographs never count the
same wall area twice. A cell only becomes usable when the old-image union fills
the whole cell; cell-centre sampling is never treated as a full cell.
"""

from dataclasses import dataclass
from math import pi

import numpy as np

from .geometry import clock_label
from .imaging.colour import rgb_luma
from .imaging.values import InputError, mapping, rounded, value_range
from .result import Reading

ELEMENT_LIMIT = 200000
RECTANGLE_LIMIT = 80000
SUBRECT_LIMIT = 4000
DARK_THRESHOLD = 0.30
QUALIFY_FRACTION = 1 / 8

# Elementary plane state codes for the repeat darkening analysis.
STATE_UNSEEN = 0
STATE_CONFIRMED_DARK = 1      # old bright, new dark, every witness agrees
STATE_OLD_DARK = 2            # already dark in the old union
STATE_NEW_BRIGHT = 3          # measured bright in the new photograph
STATE_NEW_MISSING = 4         # the new photograph has no pixel here
STATE_CONFLICT = 5            # overlapping old photographs disagree bright/dark


@dataclass(frozen=True)
class Band:
    start_mm: float
    end_mm: float
    begin_deg: float          # unwrapped, e.g. 358 for a band crossing 12 o'clock
    sweep_deg: float
    cell_mm: float
    cell_deg: float

    @property
    def end_deg(self):
        return self.begin_deg + self.sweep_deg

    @property
    def rows(self):
        count = self.sweep_deg / self.cell_deg
        if abs(count - round(count)) > 1e-9:
            raise InputError("The clock sweep must divide into whole clock cells.")
        return int(round(count))

    def cell_area(self, diameter_mm):
        return pi * diameter_mm * self.cell_mm * self.cell_deg / 360

    def band_area(self, diameter_mm):
        return pi * diameter_mm * (self.end_mm - self.start_mm) * self.sweep_deg / 360

    def summary(self):
        return {
            "start_mm": rounded(self.start_mm, 6), "end_mm": rounded(self.end_mm, 6),
            "begin_deg": rounded(self.begin_deg, 6), "end_deg": rounded(self.end_deg, 6),
            "sweep_deg": rounded(self.sweep_deg, 6),
            "begin_clock": clock_label(self.begin_deg), "end_clock": clock_label(self.end_deg),
            "cell_mm": rounded(self.cell_mm, 6), "cell_deg": rounded(self.cell_deg, 6),
            "cell_rows": self.rows,
        }


def parse_band(args, pipe):
    data = mapping(args, "Cell band")
    start = value_range(data.get("band_start_mm", 200), "Band first station (mm)", 0, pipe["length_mm"])
    end = value_range(data.get("band_end_mm", 216), "Band last station (mm)", 0, pipe["length_mm"])
    if end - start < 1:
        raise InputError("The band needs at least 1 mm of station length.")
    begin = value_range(data.get("band_begin_deg", 358), "Band beginning clock (degrees)", -3600, 3600)
    sweep = value_range(data.get("band_sweep_deg", 4), "Band clockwise sweep (degrees)", 0.25, 360)
    cell_mm = value_range(data.get("cell_width_mm", 4), "Cell axial width (mm)", 0.5, 300)
    cell_deg = value_range(data.get("cell_angle_deg", sweep), "Cell clock width (degrees)", 0.1, 360)
    if cell_deg - sweep > 1e-9 or sweep / cell_deg < 1 - 1e-9:
        raise InputError("The clock cell width must divide the band sweep into whole cells.")
    return Band(start, end, begin, sweep, cell_mm, cell_deg)


def parse_offsets(args, band):
    raw = mapping(args, "Cell options").get("axial_offsets_mm", [0, 1, 2, 3])
    if not isinstance(raw, (list, tuple)) or not raw:
        raise InputError("Provide at least one axial grid start offset in millimetres.")
    offsets = []
    for value in raw:
        offset = value_range(value, "Axial start offset (mm)", -band.cell_mm, band.cell_mm)
        if offset not in offsets:
            offsets.append(offset)
    if len(offsets) > 16:
        raise InputError("Try at most 16 axial start offsets.")
    return offsets


def parse_frames(args, band):
    raw = mapping(args, "Cell options").get("legacy_frames", [])
    if not isinstance(raw, (list, tuple)):
        raise InputError("Legacy frames must be a list.")
    frames = []
    for index, item in enumerate(raw[:64]):
        data = mapping(item, f"Legacy frame {index + 1}")
        s0 = value_range(data["station_from_mm"], "Legacy frame first station", band.start_mm, band.end_mm)
        s1 = value_range(data["station_to_mm"], "Legacy frame last station", band.start_mm, band.end_mm)
        if s1 <= s0:
            raise InputError("A legacy frame must have positive axial length.")
        t0 = value_range(data.get("angle_from_deg", band.begin_deg), "Legacy frame first clock",
                         band.begin_deg - 360, band.end_deg + 360)
        t1 = value_range(data.get("angle_to_deg", band.end_deg), "Legacy frame last clock",
                         band.begin_deg - 360, band.end_deg + 360)
        if t1 <= t0:
            raise InputError("A legacy frame must have a positive clockwise sweep.")
        frames.append({
            "name": str(data.get("name") or f"Frame {index + 1}"),
            "station_from_mm": s0, "station_to_mm": s1,
            "angle_from_deg": t0, "angle_to_deg": t1,
        })
    return frames


def _source_pixel_rects(source, band):
    """Clip every measured pixel rectangle of one source to the registered band."""
    place = source.placement
    width, height = place.width, place.height
    x_fraction = (np.arange(width + 1) / width) - .5
    y_fraction = (np.arange(height + 1) / height) - .5
    axial_dir = -1 if place.reverse_axial else 1
    clock_dir = -1 if place.reverse_clock else 1
    s_edges = place.station + x_fraction * place.axial_span * axial_dir
    a_edges = place.centre_clock + y_fraction * place.arc * clock_dir
    # Unwrap onto the continuous axis that contains the band, keeping 12 o'clock connected.
    a_edges = band.begin_deg + np.mod(a_edges - band.begin_deg, 360)

    keep_x = np.flatnonzero((s_edges[1:] > band.start_mm) & (s_edges[:-1] < band.end_mm))
    keep_y = np.flatnonzero((a_edges[1:] > band.begin_deg) & (a_edges[:-1] < band.end_deg))
    if not keep_x.size or not keep_y.size:
        return np.empty((0, 6), dtype=np.float64)

    valid = source.detector.valid[np.ix_(keep_y, keep_x)]
    yy, xx = np.nonzero(valid)
    if not yy.size:
        return np.empty((0, 6), dtype=np.float64)
    px = keep_x[xx]
    py = keep_y[yy]
    s0 = np.maximum(s_edges[px], band.start_mm)
    s1 = np.minimum(s_edges[px + 1], band.end_mm)
    t0 = np.maximum(a_edges[py], band.begin_deg)
    t1 = np.minimum(a_edges[py + 1], band.end_deg)
    ok = (s1 > s0) & (t1 > t0)
    rects = np.column_stack((s0[ok], s1[ok], t0[ok], t1[ok], px[ok].astype(float), py[ok].astype(float)))
    if rects.shape[0] > RECTANGLE_LIMIT:
        raise InputError("Too many source pixels touch this band; register a narrower station or clock band.")
    return rects


@dataclass
class Footprint:
    band: Band
    sources: list
    s_edges: np.ndarray
    t_edges: np.ndarray
    covered: np.ndarray                 # [element] bool union of every source
    source_index: np.ndarray            # [element] chosen witness source
    pixel_x: np.ndarray                 # [element] native detector column
    pixel_y: np.ndarray                 # [element] native detector row
    cover_by_source: np.ndarray         # [element, source] bool
    rects_by_source: list
    diameter_mm: float

    @property
    def element_area(self):
        ds = np.diff(self.s_edges)
        dt = np.diff(self.t_edges)
        return pi * self.diameter_mm / 360 * np.outer(dt, ds)

    def source_at(self, element):
        j, i = np.divmod(element, self.covered.shape[1])
        k = int(self.source_index[j, i])
        if k < 0:
            return None
        src = self.sources[k]
        return {
            "capture_id": src.id, "capture": src.name,
            "source_x": int(self.pixel_x[j, i]), "source_y": int(self.pixel_y[j, i]),
        }


def build_footprint(band, sources, diameter_mm):
    rects_by_source = [_source_pixel_rects(src, band) for src in sources]
    all_rects = [rects for rects in rects_by_source if rects.size]
    if not all_rects:
        raise InputError("None of the selected photographs measures any pixel inside the registered band.")
    stacked = np.vstack(all_rects)
    s_edges = np.unique(np.concatenate((stacked[:, 0], stacked[:, 1], [band.start_mm, band.end_mm])))
    t_edges = np.unique(np.concatenate((stacked[:, 2], stacked[:, 3], [band.begin_deg, band.end_deg])))
    n_s, n_t = s_edges.size - 1, t_edges.size - 1
    if n_s * n_t > ELEMENT_LIMIT:
        raise InputError("The source pixels split the band into too many elementary areas; narrow the band.")

    covered = np.zeros((n_t, n_s), dtype=bool)
    cover_by_source = np.zeros((n_t, n_s, len(sources)), dtype=bool)
    source_index = np.full((n_t, n_s), -1, dtype=np.int16)
    pixel_x = np.zeros((n_t, n_s), dtype=np.int32)
    pixel_y = np.zeros((n_t, n_s), dtype=np.int32)
    # Smallest native pixel area wins the witness slot, matching the wall map convention.
    order = sorted(range(len(sources)), key=lambda i: sources[i].placement.pixel_area)
    for i in order:
        rects = rects_by_source[i]
        if not rects.size:
            continue
        i0 = np.searchsorted(s_edges, rects[:, 0], side="left")
        i1 = np.searchsorted(s_edges, rects[:, 1], side="left")
        j0 = np.searchsorted(t_edges, rects[:, 2], side="left")
        j1 = np.searchsorted(t_edges, rects[:, 3], side="left")
        diff = np.zeros((n_t + 1, n_s + 1), dtype=np.int32)
        np.add.at(diff, (j0, i0), 1)
        np.add.at(diff, (j1, i1), 1)
        np.add.at(diff, (j0, i1), -1)
        np.add.at(diff, (j1, i0), -1)
        plane = diff.cumsum(axis=0).cumsum(axis=1)[:n_t, :n_s] > 0
        cover_by_source[:, :, i] = plane
        unassigned = plane & ~covered
        if np.any(unassigned):
            covered[unassigned] = True
            source_index[unassigned] = i
            # Each element midpoint maps back through this source's own calibration.
            uj, ui = np.nonzero(unassigned)
            mid_s = (s_edges[ui] + s_edges[ui + 1]) / 2
            mid_t = (t_edges[uj] + t_edges[uj + 1]) / 2
            x, y = sources[i].placement.detector(mid_s, mid_t)
            px_native = np.floor(x + .5).astype(np.int32)
            py_native = np.floor(y + .5).astype(np.int32)
            valid_native = sources[i].detector.valid[py_native, px_native]
            if not np.all(valid_native):
                # Numerical edge case: fall back to the rectangle with the most overlap of the midpoint.
                for k in np.flatnonzero(~valid_native):
                    overlap = (np.minimum(rects[:, 1], mid_s[k]) - np.maximum(rects[:, 0], mid_s[k])).clip(0) * \
                              (np.minimum(rects[:, 3], mid_t[k]) - np.maximum(rects[:, 2], mid_t[k])).clip(0)
                    row = rects[int(np.argmax(overlap))]
                    px_native[k] = int(row[4])
                    py_native[k] = int(row[5])
            pixel_x[unassigned] = px_native
            pixel_y[unassigned] = py_native
    return Footprint(band, sources, s_edges, t_edges, covered, source_index, pixel_x, pixel_y,
                     cover_by_source, rects_by_source, diameter_mm)


@dataclass(frozen=True)
class GridLayout:
    band: Band
    offset_mm: float
    origin_mm: float
    columns: int
    end_mm: float                 # end of the last full interior cell
    lead_margin_mm: float
    tail_margin_mm: float

    @property
    def rows(self):
        return self.band.rows

    def station_bounds(self, col):
        return self.origin_mm + col * self.band.cell_mm, self.origin_mm + (col + 1) * self.band.cell_mm

    def angle_bounds(self, row):
        return self.band.begin_deg + row * self.band.cell_deg, self.band.begin_deg + (row + 1) * self.band.cell_deg

    def summary(self):
        return {
            "offset_mm": rounded(self.offset_mm, 6), "origin_mm": rounded(self.origin_mm, 6),
            "columns": self.columns, "rows": self.rows,
            "interior_end_mm": rounded(self.end_mm, 6),
            "lead_margin_mm": rounded(self.lead_margin_mm, 6),
            "tail_margin_mm": rounded(self.tail_margin_mm, 6),
        }


def layout_for_offset(band, offset_mm):
    origin = band.start_mm + offset_mm
    if not band.start_mm - 1e-9 <= origin <= band.end_mm - 1e-9:
        raise InputError("Each axial offset must keep the grid origin inside the registered band.")
    length = band.end_mm - origin
    columns = int(np.floor(length / band.cell_mm + 1e-9))
    if columns < 1:
        raise InputError("That offset leaves no full cell inside the band.")
    end = origin + columns * band.cell_mm
    return GridLayout(band, offset_mm, origin, columns, end, origin - band.start_mm, band.end_mm - end)


def _element_cells(layout, footprint):
    s_mid = (footprint.s_edges[:-1] + footprint.s_edges[1:]) / 2
    t_mid = (footprint.t_edges[:-1] + footprint.t_edges[1:]) / 2
    col = np.floor((s_mid - layout.origin_mm) / layout.band.cell_mm + 1e-9).astype(int)
    row = np.floor((t_mid - layout.band.begin_deg) / layout.band.cell_deg + 1e-9).astype(int)
    cols, rows = np.meshgrid(col, row)
    interior = (cols >= 0) & (cols < layout.columns) & (rows >= 0) & (rows < layout.rows)
    return cols, rows, interior


def evaluate_grid(footprint, layout):
    """Full-cell coverage, exact union areas and per-cell source provenance."""
    band = layout.band
    cols, rows, interior = _element_cells(layout, footprint)
    area_plane = footprint.element_area
    cell_area = band.cell_area(footprint.diameter_mm)

    complete = np.zeros((layout.rows, layout.columns), dtype=bool)
    covered_area = np.zeros((layout.rows, layout.columns), dtype=np.float64)
    geometric_area = np.zeros_like(covered_area)
    witness_count = np.zeros((layout.rows, layout.columns), dtype=np.uint16)
    lead_covered = tail_covered = 0.0
    flat_cover = footprint.covered.ravel()
    flat_area = area_plane.ravel()
    flat_col = cols.ravel()
    flat_row = rows.ravel()
    flat_interior = interior.ravel()
    covers_flat = footprint.cover_by_source.reshape(-1, len(footprint.sources))
    for element in range(flat_area.size):
        area = flat_area[element]
        if not flat_interior[element]:
            if flat_cover[element]:
                if flat_col[element] < 0:
                    lead_covered += area
                else:
                    tail_covered += area
            continue
        r, c = int(flat_row[element]), int(flat_col[element])
        geometric_area[r, c] += area
        if flat_cover[element]:
            covered_area[r, c] += area
            witness_count[r, c] += int(covers_flat[element].sum())

    covered_fraction = np.divide(covered_area, geometric_area, out=np.zeros_like(covered_area),
                                 where=geometric_area > 0)
    complete = (geometric_area > 0) & (covered_fraction >= 1 - 1e-9)

    margin_area = band.band_area(footprint.diameter_mm) - layout.columns * layout.rows * cell_area
    margins = {
        "lead_margin_mm": rounded(layout.lead_margin_mm, 6),
        "tail_margin_mm": rounded(layout.tail_margin_mm, 6),
        "lead_covered_mm2": rounded(lead_covered, 6),
        "tail_covered_mm2": rounded(tail_covered, 6),
        "total_margin_mm2": rounded(margin_area, 6),
        "margin_covered_mm2": rounded(lead_covered + tail_covered, 6),
    }
    return {
        "layout": layout, "complete": complete, "covered_area": covered_area,
        "geometric_area": geometric_area, "cell_area": cell_area,
        "witness_count": witness_count, "margins": margins,
        "cols": cols, "rows": rows, "interior": interior,
    }


def frame_placement(layout, evaluation, frames):
    results = []
    for frame in frames:
        c0 = int(np.floor((frame["station_from_mm"] - layout.origin_mm) / layout.band.cell_mm + 1e-9))
        c1 = int(np.floor((frame["station_to_mm"] - layout.origin_mm) / layout.band.cell_mm - 1e-9))
        r0 = int(np.floor((frame["angle_from_deg"] - layout.band.begin_deg) / layout.band.cell_deg + 1e-9))
        r1 = int(np.floor((frame["angle_to_deg"] - layout.band.begin_deg) / layout.band.cell_deg - 1e-9))
        inside = 0 <= c0 and c1 < layout.columns and 0 <= r0 and r1 < layout.rows
        single = c0 == c1 and r0 == r1 and inside
        contained = bool(single and evaluation["complete"][r0, c0])
        cell_id = f"R{r0 + 1}C{c0 + 1}" if inside else None
        results.append({
            "frame": frame, "single_cell": bool(single), "contained": contained,
            "cell": cell_id,
            "status": "inside one complete cell" if contained else
                      ("inside one cell that is not complete" if single else "crosses cell boundaries - recheck"),
        })
    return results


def choose_grid(candidates, frames):
    ranked = sorted(
        candidates,
        key=lambda item: (-int(item["complete"].sum()),
                          -sum(1 for f in item["frames"] if f["contained"]),
                          item["layout"].offset_mm),
    )
    best = ranked[0]
    best_area = int(best["complete"].sum())
    best_frames = sum(1 for f in best["frames"] if f["contained"])
    notes = []
    for item in ranked[1:]:
        area = int(item["complete"].sum())
        kept = sum(1 for f in item["frames"] if f["contained"])
        if area == best_area and kept > best_frames:
            notes.append(
                f"Offset {item['layout'].offset_mm:g} mm keeps the same {area} complete cell(s) "
                f"but holds {kept} legacy frame(s) wholly inside complete cells instead of {best_frames}."
            )
        if kept == best_frames and area > best_area:
            notes.append(
                f"Offset {item['layout'].offset_mm:g} mm keeps {kept} legacy frame(s) and adds complete area."
            )
    if best_frames < len(frames):
        richer = [item for item in ranked
                  if sum(1 for f in item["frames"] if f["contained"]) > best_frames]
        if richer:
            choice = max(richer, key=lambda item: int(item["complete"].sum()))
            notes.append(
                f"Area-first choice offset {best['layout'].offset_mm:g} mm yields {best_area} complete cell(s) "
                f"but only {best_frames} of {len(frames)} legacy frame(s) sits inside one complete cell. "
                f"Offset {choice['layout'].offset_mm:g} mm holds more legacy frames with "
                f"{int(choice['complete'].sum())} complete cell(s); cross-cell frames must be re-registered. "
                "Set a forced offset to adopt that trade instead."
            )
    return ranked, notes


def darkening_dispatch(ctx):
    """Entry point used by the tool catalog; inline grid mode.

    Saved-grid mode is dispatched through Desk, which can read the immutable
    cell grid reading from the survey library.
    """
    grid_reading_id = ctx.args.get("cell_grid_reading_id")
    if grid_reading_id:
        raise InputError("Saved cell grids are opened through the Repeat change footprints grid picker.")
    band = parse_band(ctx.args, ctx.pipe)
    new_capture_id = ctx.args.get("new_capture_id") or ctx.sources[-1].id
    chosen = [s for s in ctx.sources if s.id != new_capture_id]
    if not chosen:
        raise InputError("Select at least one old witness photograph alongside the new photograph.")
    offsets = parse_offsets(ctx.args, band)
    forced = ctx.args.get("forced_offset_mm")
    if forced not in (None, ""):
        offset = value_range(forced, "Forced axial offset (mm)", -band.cell_mm, band.cell_mm)
    else:
        offset = offsets[0]
    layout = layout_for_offset(band, offset)
    threshold = value_range(ctx.args.get("dark_threshold", DARK_THRESHOLD), "Linear dark threshold", .001, 1)
    return darkening_reading(
        ctx, grid_band=band, grid_layout=layout, old_sources=chosen, threshold=threshold,
    )


def _witness_subrects(footprint, layout, cell_cols, cell_rows, cell_interior, cap=SUBRECT_LIMIT,
                      eligible=None):
    """Per-cell, per-source native pixel rectangles that genuinely witness the cell."""
    flat = footprint.covered.ravel()
    if eligible is not None:
        flat = flat & eligible.ravel()
    flat_col = cell_cols.ravel()
    flat_row = cell_rows.ravel()
    flat_interior = cell_interior.ravel()
    area_plane = footprint.element_area.ravel()
    covers = footprint.cover_by_source.reshape(-1, len(footprint.sources))
    grouped = {}
    for element in np.flatnonzero(flat & flat_interior):
        r, c = int(flat_row[element]), int(flat_col[element])
        for source_i in np.flatnonzero(covers[element]):
            key = (r, c, int(source_i))
            grouped.setdefault(key, []).append(element)
    entries = []
    for (r, c, source_i), elements in grouped.items():
        if len(entries) >= cap:
            break
        src = footprint.sources[source_i]
        first = footprint.source_at(elements[0])
        entries.append({
            "row": r, "column": c, "capture_id": src.id, "capture": src.name,
            "native_x": first["source_x"], "native_y": first["source_y"],
            "witness_elements": len(elements),
            "witness_mm2": rounded(float(area_plane[elements].sum()), 6),
        })
    return entries


def builder_reading(ctx):
    band = parse_band(ctx.args, ctx.pipe)
    offsets = parse_offsets(ctx.args, band)
    frames = parse_frames(ctx.args, band)
    forced = ctx.args.get("forced_offset_mm")
    footprint = build_footprint(band, ctx.sources, ctx.pipe["diameter_mm"])
    candidates = []
    for offset in offsets:
        layout = layout_for_offset(band, offset)
        evaluation = evaluate_grid(footprint, layout)
        evaluation["frames"] = frame_placement(layout, evaluation, frames)
        candidates.append(evaluation)
    ranked, notes = choose_grid(candidates, frames)
    if forced is not None and forced != "":
        forced_offset = value_range(forced, "Forced axial offset (mm)", -band.cell_mm, band.cell_mm)
        chosen = next((item for item in candidates if abs(item["layout"].offset_mm - forced_offset) < 1e-9), None)
        if chosen is None:
            raise InputError("The forced offset is not among the evaluated grid starts.")
        adopted_reason = "manually forced offset"
    else:
        chosen = ranked[0]
        adopted_reason = "area-first automatic choice"
    layout = chosen["layout"]
    subrects = _witness_subrects(footprint, layout, chosen["cols"], chosen["rows"], chosen["interior"])

    rows = []
    for r in range(layout.rows):
        for c in range(layout.columns):
            s0, s1 = layout.station_bounds(c)
            t0, t1 = layout.angle_bounds(r)
            held = [f["frame"]["name"] for f in chosen["frames"] if f["single_cell"]
                    and f["cell"] == f"R{r + 1}C{c + 1}"]
            rows.append({
                "row": r, "column": c, "cell": f"R{r + 1}C{c + 1}",
                "station_from_mm": rounded(s0, 4), "station_to_mm": rounded(s1, 4),
                "clock_from": clock_label(t0), "clock_to": clock_label(t1),
                "complete": bool(chosen["complete"][r, c]),
                "covered_mm2": rounded(chosen["covered_area"][r, c], 4),
                "cell_mm2": rounded(chosen["cell_area"], 4),
                "covered_fraction": rounded(chosen["covered_area"][r, c] / chosen["cell_area"], 5),
                "witness_sources": int(chosen["witness_count"][r, c]),
                "legacy_frames_inside": ", ".join(held) or None,
            })

    image = _coverage_image(chosen, layout)
    candidate_summary = [{
        "offset_mm": rounded(item["layout"].offset_mm, 4),
        "complete_cells": int(item["complete"].sum()),
        "complete_area_mm2": rounded(item["complete"].sum() * item["cell_area"], 4),
        "frames_contained": sum(1 for f in item["frames"] if f["contained"]),
        "frames_crossing": sum(1 for f in item["frames"] if not f["single_cell"]),
        "margins": item["margins"],
    } for item in ranked]
    frame_report = [
        {
            "name": f["frame"]["name"], "status": f["status"], "cell": f["cell"],
            "station_from_mm": rounded(f["frame"]["station_from_mm"], 4),
            "station_to_mm": rounded(f["frame"]["station_to_mm"], 4),
        }
        for f in chosen["frames"]
    ]

    source_refs = [{"id": s.id, "title": s.name, "run_id": s.item["run_id"]} for s in ctx.sources]
    coordinates = {
        "kind": "cell-grid", "shape": [layout.rows, layout.columns],
        "band": band.summary(), "grid": layout.summary(),
        "adopted_reason": adopted_reason,
        "source_index": source_refs,
    }
    summary = {
        "adopted_offset_mm": rounded(layout.offset_mm, 4),
        "complete_cells": int(chosen["complete"].sum()),
        "usable_cells": int(chosen["complete"].sum()),
        "complete_area_mm2": rounded(chosen["complete"].sum() * chosen["cell_area"], 4),
        "band_area_mm2": rounded(band.band_area(footprint.diameter_mm), 4),
        "lead_margin_mm": layout.lead_margin_mm, "tail_margin_mm": layout.tail_margin_mm,
        "legacy_frames_total": len(frames),
        "legacy_frames_in_one_complete_cell": sum(1 for f in chosen["frames"] if f["contained"]),
        "legacy_frames_crossing": sum(1 for f in chosen["frames"] if not f["single_cell"]),
    }
    explanation = (
        "Cells are 4 mm-style equal wall rectangles. Every original pixel counts from half-pixel edge to "
        "half-pixel edge in physical units; independent masks and this-photo gaps are excluded and overlapping "
        "source area is unioned once. A cell is usable only when old real images fill the whole cell. "
        + (" ".join(notes) if notes else "No offset conflict was found.")
    )
    layers = {
        "cell_complete": chosen["complete"].astype(np.uint8),
        "cell_covered_mm2": chosen["covered_area"].astype(np.float32),
        "cell_witness_sources": chosen["witness_count"].astype(np.uint16),
    }
    return Reading(
        "Adopted wall cell grid", explanation, summary, rows,
        ("cell", "station_from_mm", "station_to_mm", "clock_from", "clock_to", "complete",
         "covered_mm2", "cell_mm2", "covered_fraction", "witness_sources", "legacy_frames_inside"),
        image, layers, coordinates,
        {
            "band": band.summary(), "grid": layout.summary(), "candidate_offsets": candidate_summary,
            "legacy_frames": frame_report, "tradeoff_notes": notes, "margins": chosen["margins"],
            "witness_subrects": subrects, "adopted_reason": adopted_reason,
        },
    )


def _coverage_image(evaluation, layout):
    image = np.zeros((layout.rows, layout.columns, 3), dtype=np.uint8)
    image[:] = (38, 44, 56)
    image[evaluation["covered_area"] > 0] = (216, 153, 89)
    image[evaluation["complete"]] = (83, 171, 160)
    # Nearest-neighbour upscale keeps the actual adopted grid readable in the browser.
    scale = max(1, 96 // max(layout.columns, 1))
    row_scale = max(1, 160 // max(layout.rows, 1))
    return np.repeat(np.repeat(image, scale, axis=1), row_scale, axis=0)


def darkening_reading(ctx, *, grid_band, grid_layout, old_sources, threshold, grid_title=None,
                      grid_reading_id=None):
    band = grid_band
    layout = grid_layout
    new_capture_id = ctx.args.get("new_capture_id") or ctx.sources[-1].id
    if new_capture_id not in [s.id for s in ctx.sources]:
        raise InputError("The chosen new calibrated photograph is not among the selected captures.")
    new_source = next(s for s in ctx.sources if s.id == new_capture_id)
    if any(s.id == new_source.id for s in old_sources):
        raise InputError("The new photograph must be a different capture from the old grid witnesses.")
    sources = [*old_sources, new_source]
    # Completeness comes from an independent old-only footprint so the new photograph can never
    # fill a cell. The combined footprint supplies per-element repeat states on the same physical
    # rectangles; both share band pixel edges, so element midpoints map to identical cells.
    old_footprint = build_footprint(band, old_sources, ctx.pipe["diameter_mm"])
    evaluation = evaluate_grid(old_footprint, layout)
    footprint = build_footprint(band, sources, ctx.pipe["diameter_mm"])

    luma = []
    for src in sources:
        plane = rgb_luma(src.detector.rgb)
        luma.append(np.where(src.detector.valid, plane, np.nan))
    new_i = len(sources) - 1
    n_t, n_s = footprint.covered.shape
    state = np.full((n_t, n_s), STATE_UNSEEN, dtype=np.uint8)
    lower_plane = np.zeros((n_t, n_s), dtype=np.float64)
    upper_plane = np.zeros((n_t, n_s), dtype=np.float64)
    old_luma_plane = np.full((n_t, n_s), np.nan, dtype=np.float32)
    new_luma_plane = np.full((n_t, n_s), np.nan, dtype=np.float32)
    covers = footprint.cover_by_source
    area_plane = footprint.element_area

    old_cover_flat = footprint.cover_by_source[:, :, :new_i].any(axis=2).ravel()
    for element in np.flatnonzero(footprint.covered.ravel()):
        # Only the historical union is registered; new-only area is never part of a cell ledger.
        if not old_cover_flat[element]:
            continue
        j, i = np.divmod(element, n_s)
        old_idx = [k for k in range(new_i) if covers[j, i, k]]
        old_values = []
        for k in old_idx:
            native = _native_pixel_for_element(footprint, element, k)
            if native is None:
                continue
            px, py = native
            value = float(luma[k][py, px])
            old_values.append(value)
            if np.isnan(old_luma_plane[j, i]):
                old_luma_plane[j, i] = value
        new_covers = bool(covers[j, i, new_i])
        new_native = _native_pixel_for_element(footprint, element, new_i) if new_covers else None
        new_covers = new_native is not None
        if new_covers:
            px, py = new_native
            new_value = float(luma[new_i][py, px])
            new_luma_plane[j, i] = new_value
        area = area_plane[j, i]
        if not old_values:
            # No old witness at all: a later darkening can never be confirmed.
            if new_covers and new_value > threshold:
                state[j, i] = STATE_NEW_BRIGHT
            else:
                state[j, i] = STATE_NEW_MISSING
                upper_plane[j, i] = area
            continue
        old_dark_flags = [value <= threshold for value in old_values]
        if any(flag != old_dark_flags[0] for flag in old_dark_flags):
            # Overlapping real images disagree bright versus dark: hold for judgement, upper bound only.
            state[j, i] = STATE_CONFLICT
            upper_plane[j, i] = area
            continue
        if old_dark_flags[0]:
            # Already dark in the old union: excluded from new darkening.
            state[j, i] = STATE_OLD_DARK
            continue
        if not new_covers:
            # Old bright, but the new photo lacks this position.
            state[j, i] = STATE_NEW_MISSING
            upper_plane[j, i] = area
            continue
        if new_value <= threshold:
            state[j, i] = STATE_CONFIRMED_DARK
            lower_plane[j, i] = area
            upper_plane[j, i] = area
        else:
            state[j, i] = STATE_NEW_BRIGHT

    # Aggregate elementary areas into the adopted cells, mapping the combined plane onto the
    # same adopted layout independently (old-only and combined planes have different edge sets).
    s_mid = (footprint.s_edges[:-1] + footprint.s_edges[1:]) / 2
    t_mid = (footprint.t_edges[:-1] + footprint.t_edges[1:]) / 2
    col_index = np.floor((s_mid - layout.origin_mm) / band.cell_mm + 1e-9).astype(int)
    row_index = np.floor((t_mid - band.begin_deg) / band.cell_deg + 1e-9).astype(int)
    cols_grid, rows_grid = np.meshgrid(col_index, row_index)
    interior = (cols_grid >= 0) & (cols_grid < layout.columns) & (rows_grid >= 0) & (rows_grid < layout.rows)
    lower = np.zeros((layout.rows, layout.columns), dtype=np.float64)
    upper = np.zeros_like(lower)
    state_seen = [set() for _ in range(lower.size)]
    flat = footprint.covered.ravel()
    old_cover_flat2 = footprint.cover_by_source[:, :, :new_i].any(axis=2).ravel()
    for element in np.flatnonzero(flat):
        if not interior.ravel()[element] or not old_cover_flat2[element]:
            continue
        r, c = rows_grid.ravel()[element], cols_grid.ravel()[element]
        lower[r, c] += lower_plane.ravel()[element]
        upper[r, c] += upper_plane.ravel()[element]
        state_seen[r * layout.columns + c].add(int(state.ravel()[element]))

    cell_area = band.cell_area(footprint.diameter_mm)
    table_rows = []
    verdict_plane = np.zeros((layout.rows, layout.columns), dtype=np.uint8)
    for r in range(layout.rows):
        for c in range(layout.columns):
            s0, s1 = layout.station_bounds(c)
            t0, t1 = layout.angle_bounds(r)
            lo_frac = lower[r, c] / cell_area
            up_frac = upper[r, c] / cell_area
            if not evaluation["complete"][r, c]:
                verdict = "not an adopted complete cell"
                code = 0
            elif lo_frac >= QUALIFY_FRACTION:
                verdict = "qualified"
                code = 1
            elif up_frac < QUALIFY_FRACTION:
                verdict = "not qualified"
                code = 2
            else:
                verdict = "evidence gap - source position needed"
                code = 3
            verdict_plane[r, c] = code
            table_rows.append({
                "row": r, "column": c, "cell": f"R{r + 1}C{c + 1}",
                "station_from_mm": rounded(s0, 4), "station_to_mm": rounded(s1, 4),
                "clock_from": clock_label(t0), "clock_to": clock_label(t1),
                "complete": bool(evaluation["complete"][r, c]),
                "confirmed_lower_mm2": rounded(lower[r, c], 4),
                "possible_upper_mm2": rounded(upper[r, c], 4),
                "cell_mm2": rounded(cell_area, 4),
                "lower_fraction": rounded(lo_frac, 5), "upper_fraction": rounded(up_frac, 5),
                "verdict": verdict,
                "states": ", ".join(sorted(_STATE_NAMES[k] for k in state_seen[r * layout.columns + c])),
            })

    state_counts = {name: int(np.count_nonzero(state == code)) for code, name in _STATE_NAMES.items()}
    state_areas = {
        name: rounded(float(area_plane[state == code].sum()), 4)
        for code, name in _STATE_NAMES.items()
    }
    image = _darkening_image(verdict_plane, evaluation, layout)
    old_gate = footprint.cover_by_source[:, :, :new_i].any(axis=2)
    subrects = _witness_subrects(footprint, layout, cols_grid, rows_grid, interior, eligible=old_gate)
    source_refs = [{"id": s.id, "title": s.name, "run_id": s.item["run_id"]} for s in sources]
    coordinates = {
        "kind": "cell-darkening", "shape": [layout.rows, layout.columns],
        "band": band.summary(), "grid": layout.summary(),
        "source_index": source_refs, "new_capture_id": new_source.id,
        "dark_threshold": threshold, "grid_reading_id": grid_reading_id,
    }
    summary = {
        "new_photograph": new_source.name, "linear_dark_threshold": threshold,
        "qualified_cells": int((verdict_plane == 1).sum()),
        "not_qualified_cells": int((verdict_plane == 2).sum()),
        "evidence_gap_cells": int((verdict_plane == 3).sum()),
        "confirmed_new_dark_mm2": rounded(float(lower.sum()), 4),
        "possible_new_dark_upper_mm2": rounded(float(upper.sum()), 4),
        "conflict_element_areas_mm2": state_areas["conflict"],
        "new_missing_areas_mm2": state_areas["new missing"],
        "source_grid": grid_title or "inline grid",
    }
    explanation = (
        "Dark means linear luminance at or below the threshold. Only positions that were bright in every old "
        "witness and are dark in the new calibrated photograph enter the confirmed lower bound. Already-dark "
        "positions and positions now bright are excluded; missing new pixels and bright/dark conflicts between "
        "overlapping old photos can only raise the possible upper bound and are held for judgement. A complete "
        "cell qualifies at one eighth confirmed area, fails below one eighth possible area, or is otherwise an "
        "evidence gap awaiting an in-position source."
    )
    layers = {
        "dark_state": state, "verdict": verdict_plane,
        "confirmed_lower_mm2": lower.astype(np.float32),
        "possible_upper_mm2": upper.astype(np.float32),
        "old_linear_luma": old_luma_plane, "new_linear_luma": new_luma_plane,
        "cell_complete": evaluation["complete"].astype(np.uint8),
    }
    return Reading(
        "Repeat cell darkening", explanation, summary, table_rows,
        ("cell", "station_from_mm", "station_to_mm", "clock_from", "clock_to", "complete",
         "confirmed_lower_mm2", "possible_upper_mm2", "cell_mm2", "lower_fraction", "upper_fraction",
         "verdict", "states"),
        image, layers, coordinates,
        {"state_element_counts": state_counts, "state_areas_mm2": state_areas,
         "band": band.summary(), "grid": layout.summary(), "witness_subrects": subrects},
    )


_STATE_NAMES = {
    STATE_UNSEEN: "unseen", STATE_CONFIRMED_DARK: "confirmed dark", STATE_OLD_DARK: "already dark",
    STATE_NEW_BRIGHT: "new bright", STATE_NEW_MISSING: "new missing", STATE_CONFLICT: "conflict",
}


def _native_pixel_for_element(footprint, element, source_i):
    """Native pixel of one source whose half-pixel rectangle contains this element's midpoint."""
    if not footprint.cover_by_source.reshape(-1, len(footprint.sources))[element, source_i]:
        return None
    j, i = np.divmod(element, footprint.covered.shape[1])
    src = footprint.sources[source_i]
    place = src.placement
    s_mid = (footprint.s_edges[i] + footprint.s_edges[i + 1]) / 2
    t_mid = (footprint.t_edges[j] + footprint.t_edges[j + 1]) / 2
    x, y = place.detector(s_mid, t_mid)
    px = int(np.floor(x + .5))
    py = int(np.floor(y + .5))
    if 0 <= px < place.width and 0 <= py < place.height and src.detector.valid[py, px]:
        return px, py
    rects = footprint.rects_by_source[source_i]
    if not rects.size:
        return None
    overlap = (np.minimum(rects[:, 1], s_mid) - np.maximum(rects[:, 0], s_mid)).clip(0) * \
              (np.minimum(rects[:, 3], t_mid) - np.maximum(rects[:, 2], t_mid)).clip(0)
    if np.any(overlap > 0):
        row = rects[int(np.argmax(overlap))]
        return int(row[4]), int(row[5])
    # Coverage was built from these rectangles, so choose the nearest measured one.
    distance = np.abs((rects[:, 0] + rects[:, 1]) / 2 - s_mid) + \
        np.abs((rects[:, 2] + rects[:, 3]) / 2 - t_mid)
    row = rects[int(np.argmin(distance))]
    return int(row[4]), int(row[5])


def _darkening_image(verdict, evaluation, layout):
    palette = np.array([
        (38, 44, 56),    # not an adopted cell
        (63, 121, 191),  # qualified
        (106, 193, 158), # not qualified
        (233, 165, 94),  # evidence gap
    ], dtype=np.uint8)
    image = palette[verdict]
    image[~evaluation["complete"]] = (52, 60, 72)
    scale = max(1, 96 // max(layout.columns, 1))
    row_scale = max(1, 160 // max(layout.rows, 1))
    return np.repeat(np.repeat(image, scale, axis=1), row_scale, axis=0)


def band_layout_from_reading(reading):
    """Rebuild the exact Band and GridLayout stored inside a saved cell grid reading."""
    info = reading["coordinates"]
    if info.get("kind") != "cell-grid":
        raise InputError("The chosen saved reading is not an adopted wall cell grid.")
    b = info["band"]
    g = info["grid"]
    band = Band(
        float(b["start_mm"]), float(b["end_mm"]), float(b["begin_deg"]), float(b["sweep_deg"]),
        float(b["cell_mm"]), float(b["cell_deg"]),
    )
    layout = GridLayout(
        band, float(g["offset_mm"]), float(g["origin_mm"]), int(g["columns"]),
        float(g["interior_end_mm"]), float(g["lead_margin_mm"]), float(g["tail_margin_mm"]),
    )
    return band, layout


def cell_witness(reading, arrays, raw):
    from .imaging.values import integer
    info = reading["coordinates"]
    height, width = info["shape"]
    row = integer(raw.get("row"), "Cell row", 0, height - 1)
    col = integer(raw.get("column"), "Cell column", 0, width - 1)
    band = info["band"]
    grid = info["grid"]
    origin = grid["origin_mm"]
    cell_mm = band["cell_mm"]
    cell_deg = band["cell_deg"]
    s0 = origin + col * cell_mm
    t0 = band["begin_deg"] + row * cell_deg
    subrects = [item for item in reading.get("extra", {}).get("witness_subrects", [])
                if item["row"] == row and item["column"] == col]
    witnesses = []
    for item in subrects:
        witnesses.append({
            "capture_id": item["capture_id"], "capture": item["capture"],
            "source_x": item["native_x"], "source_y": item["native_y"],
            "witness_mm2": item["witness_mm2"], "witness_elements": item["witness_elements"],
        })
    result = {
        "cell": f"R{row + 1}C{col + 1}", "row": row, "column": col,
        "station_mm": rounded((s0 + cell_mm / 2), 5),
        "station_from_mm": rounded(s0, 5), "station_to_mm": rounded(s0 + cell_mm, 5),
        "clock": clock_label(t0 + cell_deg / 2),
        "clock_from_deg": rounded(t0 % 360, 5), "clock_to_deg": rounded((t0 + cell_deg) % 360, 5),
        "witnesses": witnesses,
    }
    if info["kind"] == "cell-darkening":
        table = {item["cell"]: item for item in reading["rows"]}
        result["darkening"] = table.get(f"R{row + 1}C{col + 1}")
        result["new_capture_id"] = info.get("new_capture_id")
        result["dark_threshold"] = info.get("dark_threshold")
    return result
