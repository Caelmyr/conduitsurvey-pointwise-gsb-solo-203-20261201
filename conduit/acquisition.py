"""Inspection-run evidence and camera-site handover diagnostics."""

from dataclasses import dataclass
from datetime import datetime

import numpy as np
from PIL import Image, ImageDraw

from .geometry import clock_label, project_wall
from .imaging.colour import rgb_luma
from .imaging.render import heatmap
from .imaging.values import InputError, integer, rounded, value_range
from .result import Reading, field_coordinates
from .wallmap import make_window, pair_maps, wall_sources


@dataclass
class NominalCapture:
    source: object
    station_mask: np.ndarray
    visible_arc: np.ndarray
    weak_arc: np.ndarray
    matching_cells: int


def station_evidence(src, stations, clocks, minimum):
    _, valid, _, _ = project_wall(src.detector, src.placement, stations, clocks)
    ranges = valid.mean(axis=0)
    envelope = (stations[0] >= src.placement.start) & (stations[0] <= src.placement.end)
    qualified = ranges >= minimum
    weak = envelope & (ranges < minimum)
    return NominalCapture(src, envelope, qualified, weak, int(valid.sum()))


def audit_marks(scans, raw, step):
    pairs = []
    for first, second in zip(scans[:-1], scans[1:], strict=True):
        from_time = datetime.fromisoformat(first.source.item["geometry"]["captured_at"])
        to_time = datetime.fromisoformat(second.source.item["geometry"]["captured_at"])
        delay = (to_time - from_time).total_seconds()
        distance = second.source.placement.station - first.source.placement.station
        overlap = first.visible_arc & second.visible_arc
        both_nominal = first.station_mask & second.station_mask
        missing_arcs = both_nominal & ~overlap
        state = "expected progression"
        if raw == "with-station" and distance < 0 or raw == "against-station" and distance > 0:
            state = "opposed station order"
        elif distance == 0:
            state = "same recorded station"
        if delay == 0:
            state = "same recorded timestamp" if state == "expected progression" else state + " / time tie"
        pairs.append({
            "first": first.source.name, "second": second.source.name,
            "delta_station_mm": rounded(distance, 3), "elapsed_s": rounded(delay, 3),
            "nominal_overlap_mm": rounded(both_nominal.sum() * step, 3),
            "supported_overlap_mm": rounded(overlap.sum() * step, 3),
            "unconfirmed_overlap_mm": rounded(missing_arcs.sum() * step, 3),
            "reading": state,
        })
    return pairs


def sequence_review(ctx):
    sources = wall_sources(ctx)
    if len(ctx.runs) != 1:
        raise InputError("Choose one inspection run for the acquisition ledger.")
    requested_window = make_window(ctx, sources)
    threshold = value_range(ctx.args.get("minimum_arc_fraction", .35), "Minimum supported arc fraction", .02, 1)
    stations, clocks = requested_window.coordinates()
    captures = [station_evidence(s, stations, clocks, threshold) for s in sources]
    table = audit_marks(captures, ctx.runs[0]["direction"], requested_window.pitch_mm)
    cells = np.zeros((len(sources), requested_window.width), dtype=np.uint8)
    rows = []
    for index, view in enumerate(captures):
        cells[index, view.station_mask] = 1
        cells[index, view.visible_arc] = 2
        place = view.source.placement
        rows.append({
            "capture": view.source.name, "time": view.source.item["geometry"]["captured_at"],
            "station_mm": rounded(place.station, 4), "wall_start_mm": rounded(place.start, 4),
            "wall_end_mm": rounded(place.end, 4), "clock": clock_label(place.centre_clock),
            "nominal_positions": int(view.station_mask.sum()), "supported_positions": int(view.visible_arc.sum()),
            "weak_positions": int(view.weak_arc.sum()), "observed_cells": view.matching_cells,
        })
    colors = np.array([(39, 48, 61), (203, 151, 91), (99, 195, 172)], dtype=np.uint8)
    image = Image.fromarray(colors[np.repeat(cells, 20, axis=0)])
    draw = ImageDraw.Draw(image)
    for i, view in enumerate(captures):
        draw.line([(0, 20 * i), (image.width, 20 * i)], fill=(223, 228, 227), width=1)
        draw.text((5, 20 * i + 4), view.source.name.split(" · ")[0], fill=(246, 248, 242))
    return Reading(
        "Run acquisition ledger",
        "Each row follows the capture time. Nominal station coverage is separated from sufficient measured arc for that photo.",
        {
            "runs": 1, "captured_photos": len(rows), "supported_arc_threshold": threshold,
            "adjacent_observations": len(table),
            "opposed_order": sum("opposed" in item["reading"] for item in table),
            "confirmed_overlap_mm": rounded(sum(item["supported_overlap_mm"] for item in table), 4),
        },
        rows, tuple(rows[0]), np.array(image), {"capture_lanes": cells},
        {"kind": "timeline", "station_window": requested_window.summary(), "photos": [s.id for s in sources]},
        {"adjacent_captures": table, "clockwise_selection": requested_window.summary()},
    )


def _run_sections(labels, select):
    low = None
    result = []
    for x, belongs in enumerate(labels):
        if belongs == select and low is None:
            low = x
        if belongs != select and low is not None:
            result.append((low, x))
            low = None
    if low is not None:
        result.append((low, len(labels)))
    return result


def optical_handoff(ctx):
    first, second, window, a, b = pair_maps(ctx)
    support = a.valid & b.valid
    count = support.sum(axis=0)
    first_light = rgb_luma(np.rint(a.rgb).astype(np.uint8))
    second_light = rgb_luma(np.rint(b.rgb).astype(np.uint8))
    difference = second_light - first_light
    matching_floor = value_range(ctx.args.get("matching_fraction", .60), "Required paired arc fraction", .05, 1)
    max_variation = value_range(ctx.args.get("maximum_spread", .12), "Maximum light difference MAD", .001, .6)
    light_floor = value_range(ctx.args.get("minimum_reference_light", .06), "Minimum measured light", .001, .8)
    required = int(np.ceil(window.height * matching_floor))
    measured_states = []
    rows = []
    for x in range(window.width):
        subset = support[:, x] & (first_light[:, x] >= light_floor) & (second_light[:, x] >= light_floor)
        data = difference[:, x][subset]
        middle = float(np.median(data)) if data.size else None
        spread = float(np.median(np.abs(data - middle))) if data.size else None
        state = "matching arc"
        if not count[x]:
            state = "no common sample"
        elif data.size < required:
            state = "incomplete arc"
        elif spread > max_variation:
            state = "nonuniform light shift"
        measured_states.append(state)
        s, _ = window.position(x, 0)
        rows.append({
            "station_mm": rounded(s, 4), "paired_samples": int(count[x]), "above_minimum_signal": int(data.size),
            "median_linear_difference": rounded(middle, 6) if middle is not None else None,
            "light_difference_mad": rounded(spread, 6) if spread is not None else None, "status": state,
        })
    runs = []
    for state in dict.fromkeys(measured_states):
        for lo, hi in _run_sections(measured_states, state):
            runs.append({
                "status": state, "from_mm": rounded(window.start + lo * window.pitch_mm, 4),
                "to_mm": rounded(window.start + hi * window.pitch_mm, 4),
                "physical_length_mm": rounded((hi - lo) * window.pitch_mm, 4),
            })
    median_distance = np.where(support, difference, np.nan)
    visual, span = heatmap(median_distance, support, {"palette": "icefire"})
    runs.sort(key=lambda item: item["from_mm"])
    return Reading(
        "Repeat light comparability",
        "This check groups stations by common visibility and local light differences. It does not attribute the difference to the material.",
        {"matching_stations": measured_states.count("matching arc"), "paired_stations": int((count > 0).sum()),
         "usable_arc_percent": matching_floor * 100, "maximum_luma_mad": max_variation,
         "unseen_stations": measured_states.count("no common sample")},
        rows, tuple(rows[0]), visual, {**a.layers("first_"), **b.layers("second_"), "luma_delta": median_distance},
        field_coordinates(window, [first, second]), {"station_ledger": runs, "display": span.payload()},
    )


def repeat_extent(ctx):
    first, second, window, a, b = pair_maps(ctx)
    covered = a.valid & b.valid
    difference = np.subtract(b.rgb, a.rgb)
    magnitude = np.max(np.abs(difference), axis=2)
    code_cutoff = value_range(ctx.args.get("channel_change_codes", 18), "Report changes at least this many codes", 1, 240)
    worth = covered & (magnitude >= code_cutoff)
    min_cells = integer(ctx.args.get("minimum_component_cells", 4), "Minimum changed footprint size", 1, 1200)
    # A reported envelope follows one contiguous measured support footprint. Clipped areas stay open.
    from scipy.ndimage import binary_dilation, find_objects, label
    labels, n = label(worth)
    raw_counts = np.bincount(labels.ravel(), minlength=n + 1)
    selected = np.flatnonzero(raw_counts >= min_cells)
    selected = selected[selected != 0]
    selected = sorted(selected, key=lambda i: (-raw_counts[i], i))
    scenes = find_objects(labels)
    rows = []
    highlighted = np.isin(labels, selected)
    for key in selected[:180]:
        (yy, xx) = scenes[key - 1]
        mask = labels == key
        support = binary_dilation(mask) & ~mask
        lost = bool(np.any(support & ~covered))
        stats = magnitude[mask]
        start_s, first_a = window.position(xx.start, yy.start)
        end_s, last_a = window.position(xx.stop - 1, yy.stop - 1)
        cells = int(raw_counts[key])
        rows.append({
            "change": int(key), "cells": cells, "area_mm2": rounded(cells * window.area(ctx.pipe["diameter_mm"]), 2),
            "first_station_mm": rounded(start_s, 4), "last_station_mm": rounded(end_s, 4),
            "first_clock": clock_label(first_a), "last_clock": clock_label(last_a),
            "largest_channel_change": rounded(np.max(stats), 3), "median_channel_change": rounded(np.median(stats), 3),
            "evidence_edge": "touches unobserved" if lost else "within shared evidence",
        })
    visual, span = heatmap(magnitude, covered, {"palette": "lagoon"})
    visual[highlighted] = (238, 165, 94)
    return Reading(
        "Repeat change footprints",
        "Connected differences are bounded by actual common support. The observed area of a changed footprint may end at an unmeasured edge.",
        {
            "shared_cells": int(covered.sum()), "changed_footprints": len(selected),
            "listed_footprints": len(rows), "changed_area_mm2": rounded(highlighted.sum() * window.area(ctx.pipe["diameter_mm"]), 2),
            "source_code_threshold": code_cutoff,
        },
        rows, ("change", "cells", "area_mm2", "first_station_mm", "last_station_mm",
               "first_clock", "last_clock", "largest_channel_change", "median_channel_change", "evidence_edge"),
        visual, {**a.layers("first_"), **b.layers("second_"), "labelled_change": labels},
        field_coordinates(window, [first, second]), {"display": span.payload()},
    )
