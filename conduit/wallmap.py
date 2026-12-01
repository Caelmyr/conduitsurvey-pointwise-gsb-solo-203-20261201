"""Measured wall coverage, take provenance, and observations across capture runs."""

from dataclasses import dataclass
from itertools import groupby

import numpy as np

from .geometry import Window, clock_label, project_wall
from .imaging.colour import rgb_lab, rgb_luma
from .imaging.render import heatmap
from .imaging.values import InputError, integer, mapping, rounded, value_range
from .result import Reading, field_coordinates


@dataclass
class WallGrid:
    window: Window
    rgb: np.ndarray
    count: np.ndarray
    source_index: np.ndarray
    source_x: np.ndarray
    source_y: np.ndarray
    source_args: list

    @property
    def valid(self):
        return self.count > 0

    def source_at(self, row, col):
        i = int(self.source_index[row, col])
        if i < 0:
            return None
        src = self.source_args[i]
        return {
            "capture_id": src.id,
            "capture": src.name,
            "source_x": rounded(self.source_x[row, col], 4),
            "source_y": rounded(self.source_y[row, col], 4),
        }

    def layers(self, prefix=""):
        return {
            prefix + "rgb": self.rgb,
            prefix + "support_count": self.count,
            prefix + "source_index": self.source_index,
            prefix + "source_x": self.source_x,
            prefix + "source_y": self.source_y,
        }


def wall_sources(workspace):
    sources = [source for source in workspace.sources if source.item["geometry"]["role"] == "wall"]
    if not sources:
        raise InputError("Choose a wall capture or an inspection run with at least one wall capture.")
    return sorted(sources, key=lambda s: (s.item["geometry"]["captured_at"], s.id))


def overlap_defaults(sources, pipe):
    start = min(source.placement.start for source in sources)
    end = max(source.placement.end for source in sources)
    return max(0, start), min(end, pipe["length_mm"]), 0, 360


def make_window(workspace, sources):
    defaults = overlap_defaults(sources, workspace.pipe)
    options = dict(mapping(workspace.args.get("window") or {}, "Wall window"))
    options.setdefault("pitch_mm", max(1, (defaults[1] - defaults[0]) / 480))
    return Window.parse(options, workspace.pipe, defaults=defaults)


def field(window, sources):
    station, angle = window.coordinates()
    shape = angle.shape
    count = np.zeros(shape, dtype=np.uint16)
    rgb = np.zeros((*shape, 3), dtype=np.float32)
    source_idx = np.full(shape, -1, np.int16)
    source_x = np.full(shape, np.nan, np.float32)
    source_y = np.full(shape, np.nan, np.float32)
    best_pitch = np.full(shape, np.inf)
    for i, src in enumerate(sources):
        place = src.placement
        if window.end < place.start or window.start > place.end:
            continue
        data, visible, x, y = project_wall(src.detector, place, station, angle)
        count += visible
        chosen = visible & (place.pixel_area < best_pitch)
        if np.any(chosen):
            best_pitch[chosen] = place.pixel_area
            rgb[chosen] = data[chosen]
            source_idx[chosen] = i
            source_x[chosen] = x[chosen]
            source_y[chosen] = y[chosen]
    return WallGrid(window, rgb, count, source_idx, source_x, source_y, sources)


def gap_span(states, widths, origin):
    ends = np.concatenate(([0], np.cumsum(widths))) + origin
    if len(states) + 1 != len(ends):
        raise ValueError("Geometry and measured states disagree.")
    cursor = 0
    ranges = []
    for state, group in groupby(states):
        size = len(list(group))
        next_cursor = cursor + size
        ranges.append((state, float(ends[cursor]), float(ends[next_cursor]), size))
        cursor = next_cursor
    return ranges


def coverage_colour(grid):
    image = np.zeros((*grid.count.shape, 3), dtype=np.uint8)
    image[grid.count == 0] = (38, 44, 56)
    image[grid.count == 1] = (83, 171, 160)
    image[grid.count == 2] = (142, 207, 185)
    image[grid.count > 2] = (233, 181, 96)
    return image


def evidence_picture(grid):
    drawn = np.rint(grid.rgb).astype(np.uint8)
    rows, columns = np.indices(grid.count.shape)
    pattern = ((columns // 4 + rows // 4) % 2) == 0
    drawn[~grid.valid & pattern] = (32, 43, 55)
    drawn[~grid.valid & ~pattern] = (47, 57, 70)
    return drawn


def wall_coverage(ctx):
    sources = wall_sources(ctx)
    window = make_window(ctx, sources)
    grid = field(window, sources)
    measured = int(grid.valid.sum())
    area = window.area(ctx.pipe["diameter_mm"])
    bins = min(18, window.height)
    rows = []
    for group in np.array_split(np.arange(window.height), bins):
        local = grid.count[group, :]
        first = window.begin_angle + group[0] * window.pitch_deg
        last = window.begin_angle + (group[-1] + 1) * window.pitch_deg
        rows.append({
            "first_clock": clock_label(first),
            "last_clock": clock_label(last),
            "measured_cells": int(np.count_nonzero(local)),
            "repeated_cells": int(np.count_nonzero(local > 1)),
            "unseen_cells": int(np.count_nonzero(local == 0)),
            "measured_mm2": rounded(np.count_nonzero(local) * area, 2),
        })
    return Reading(
        "Wall coverage",
        "A cell counts when one capture fully supports its sample. A wall area with no measured original stays dark.",
        {
            "source_photographs": len(sources),
            "measured_cells": measured,
            "unseen_cells": int(grid.count.size - measured),
            "repeated_cells": int((grid.count > 1).sum()),
            "measured_percent": rounded(100 * measured / grid.count.size, 2),
            "wall_area_mm2": rounded(measured * area, 2),
        },
        rows, ("first_clock", "last_clock", "measured_cells", "repeated_cells", "unseen_cells", "measured_mm2"),
        coverage_colour(grid),
        grid.layers(),
        field_coordinates(window, sources),
        {"legend": {"unseen": "ink", "one source": "teal", "two sources": "light teal", "three or more": "amber"}},
    )


def support_spans(ctx):
    sources = wall_sources(ctx)
    window = make_window(ctx, sources)
    grid = field(window, sources)
    needed = value_range(ctx.args.get("minimum_arc_fraction", .5), "Required fraction of arc", .02, 1)
    ratio = grid.valid.mean(axis=0)
    states = np.where(ratio == 0, "unseen", np.where(ratio >= needed, "enough arc", "partial arc"))
    spans = gap_span(states, np.full(window.width, window.pitch_mm), window.start)
    rows = []
    for state, start, end, number in spans:
        lo = int(round((start - window.start) / window.pitch_mm))
        hi = lo + number
        rows.append({
            "state": state,
            "from_station_mm": rounded(start, 4),
            "to_station_mm": rounded(end, 4),
            "length_mm": rounded(end - start, 4),
            "grid_stations": number,
            "least_arc_percent": rounded(100 * np.min(ratio[lo:hi]), 2),
        })
    total = {status: rounded(sum(b - a for s, a, b, _ in spans if s == status), 4)
             for status in ("enough arc", "partial arc", "unseen")}
    image = evidence_picture(grid)
    fails = states != "enough arc"
    image[:, fails, 0] = np.maximum(image[:, fails, 0], 117)
    return Reading(
        "Longitudinal support",
        "The station ledger distinguishes no frame evidence from stations that show only part of the requested wall arc.",
        {"required_arc_percent": needed * 100, "eligible_length_mm": total["enough arc"],
         "partial_length_mm": total["partial arc"], "unseen_length_mm": total["unseen"],
         "station_intervals": len(rows)},
        rows, ("state", "from_station_mm", "to_station_mm", "length_mm", "grid_stations", "least_arc_percent"),
        image, grid.layers(), field_coordinates(window, sources),
        {"station_order": "Increasing from the named datum."},
    )


def clock_section(ctx):
    sources = wall_sources(ctx)
    window = make_window(ctx, sources)
    grid = field(window, sources)
    middle = value_range(ctx.args.get("station_mm", (window.start + window.end) * .5),
                         "Section station", window.start, window.end)
    col = int(np.clip(np.rint((middle - window.start) / window.pitch_mm - .5), 0, window.width - 1))
    values = grid.count[:, col]
    spans = gap_span(np.where(values == 0, "unseen", np.where(values > 1, "repeat", "single")),
                     np.full(window.height, window.pitch_deg), window.begin_angle)
    rows = [{
        "state": label,
        "begin_deg": rounded(a % 360, 4),
        "end_deg": rounded(b % 360, 4),
        "sweep_deg": rounded(b - a, 4),
        "length_mm": rounded((b - a) / 360 * sources[0].placement.circumference, 4),
        "samples": n,
    } for label, a, b, n in spans]
    image = evidence_picture(grid)
    image[:, col, :] = (249, 181, 106)
    station, _ = window.position(col, 0)
    return Reading(
        "Clock on one station",
        "Circumferential intervals follow the requested sweep clockwise. Unseen sections have no ring reading.",
        {"requested_station_mm": rounded(middle, 4), "sampled_station_mm": rounded(station, 4),
         "measured_arc_deg": rounded(np.count_nonzero(values) * window.pitch_deg, 4),
         "unseen_arc_deg": rounded(np.count_nonzero(values == 0) * window.pitch_deg, 4),
         "repeat_arc_deg": rounded(np.count_nonzero(values > 1) * window.pitch_deg, 4)},
        rows, ("state", "begin_deg", "end_deg", "sweep_deg", "length_mm", "samples"),
        image, grid.layers(), field_coordinates(window, sources), {"selected_column": col},
    )


def pair_groups(ctx):
    first, second = ctx.pair
    if first.item["geometry"]["role"] == "reference" or second.item["geometry"]["role"] == "reference":
        raise InputError("Choose two inspection photos of the wall or a detail.")
    return first, second


def pair_maps(ctx):
    first, second = pair_groups(ctx)
    window = make_window(ctx, [first, second])
    a = field(window, [first])
    b = field(window, [second])
    return first, second, window, a, b


def replay_neighbourhood(ctx):
    first, second, window, a, b = pair_maps(ctx)
    codes = a.valid.astype(np.uint8) + 2 * b.valid.astype(np.uint8)
    names = ("neither", "first only", "second only", "both")
    image = np.array([(33, 40, 54), (80, 144, 195), (216, 153, 89), (106, 193, 158)], dtype=np.uint8)[codes]
    sizes = np.bincount(codes.ravel(), minlength=4)
    rows = [
        {"evidence": n, "cells": int(value), "percent": rounded(100 * value / codes.size, 2),
         "area_mm2": rounded(value * window.area(ctx.pipe["diameter_mm"]), 2)}
        for n, value in zip(names, sizes, strict=True)
    ]
    return Reading(
        "Repeat support comparison",
        "A physical wall cell may be available in either capture, both or neither. A repeat comparison can use only the intersection.",
        {"first": first.name, "second": second.name, "paired_cells": int(sizes[3]), "first_only": int(sizes[1]),
         "second_only": int(sizes[2]), "missing_both": int(sizes[0])},
        rows, ("evidence", "cells", "percent", "area_mm2"), image,
        {**a.layers("first_"), **b.layers("second_"), "paired_states": codes},
        field_coordinates(window, [first, second]),
    )


def colour_comparison(ctx):
    first, second, window, a, b = pair_maps(ctx)
    cutoff = value_range(ctx.args.get("delta_e", 5), "Color difference threshold", .25, 90)
    support = a.valid & b.valid
    lab0 = rgb_lab(np.rint(a.rgb).astype(np.uint8))
    lab1 = rgb_lab(np.rint(b.rgb).astype(np.uint8))
    delta = np.where(support, np.linalg.norm(lab1 - lab0, axis=2), np.nan)
    brightness = np.where(support, rgb_luma(np.rint(b.rgb).astype(np.uint8)) - rgb_luma(np.rint(a.rgb).astype(np.uint8)), np.nan)
    groups = min(12, window.width)
    rows = []
    for group in np.array_split(np.arange(window.width), groups):
        section = delta[:, group]
        native = section[np.isfinite(section)]
        rows.append({
            "first_station_mm": rounded(window.start + group[0] * window.pitch_mm, 3),
            "last_station_mm": rounded(window.start + (group[-1] + 1) * window.pitch_mm, 3),
            "shared": int(native.size),
            "exceeds": int((native >= cutoff).sum()),
            "median_delta_e76": rounded(np.median(native), 4) if native.size else None,
        })
    image, legend = heatmap(delta, support, {"palette": "lagoon"})
    valid = delta[support]
    return Reading(
        "Repeat wall colour",
        "Display-referred colour differences are measured on shared support. A lighting change can also alter the readout.",
        {"first": first.name, "second": second.name, "paired_cells": int(support.sum()),
         "delta_e76_threshold": cutoff, "median_delta_e76": rounded(np.median(valid), 4) if valid.size else None,
         "cells_over_threshold": int((valid >= cutoff).sum())},
        rows, ("first_station_mm", "last_station_mm", "shared", "exceeds", "median_delta_e76"),
        image, {**a.layers("first_"), **b.layers("second_"), "delta_e76": delta,
                "linear_luma_delta": brightness, "comparison_support": support},
        field_coordinates(window, [first, second]), {"palette": legend.payload()},
    )


def point_witness(reading, arrays, raw):
    info = reading["coordinates"]
    if info.get("kind") != "pipe-wall":
        raise InputError("The saved result has no wall-coordinate witness.")
    height, width = info["shape"]
    row = integer(raw.get("row"), "Wall map row", 0, height - 1)
    col = integer(raw.get("column"), "Wall map column", 0, width - 1)
    saved = info["window"]
    window = Window(saved["start_mm"], saved["end_mm"], saved["begin_deg"], saved["sweep_deg"], width, height)
    station, angle = window.position(col, row)
    locations = []
    refs = info["source_index"]
    for prefix in ("", "first_", "second_"):
        count = arrays.get(prefix + "support_count")
        if count is None:
            continue
        index = int(arrays[prefix + "source_index"][row, col])
        entry = {"side": prefix.rstrip("_") or "wall", "supporting_photos": int(count[row, col]), "original": None}
        if index >= 0:
            src = refs[1] if prefix == "second_" else refs[index]
            entry["original"] = {
                **src,
                "source_x": rounded(arrays[prefix + "source_x"][row, col], 5),
                "source_y": rounded(arrays[prefix + "source_y"][row, col], 5),
                "interpolated_rgb": arrays[prefix + "rgb"][row, col].tolist(),
            }
        locations.append(entry)
    return {
        "station_mm": rounded(station, 5),
        "clock_deg": rounded(angle, 5),
        "clock": clock_label(angle),
        "locations": locations,
    }
