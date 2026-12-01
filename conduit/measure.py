"""Original-camera records for stations, surface traces, joints and candidate footprints."""

from dataclasses import dataclass
from itertools import groupby

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, find_objects, label, median_filter

from .geometry import sample_grid
from .imaging.colour import inspect_point, rgb_luma
from .imaging.render import checker_raw, decorate_layer
from .imaging.spatial import distance_to_invalid, image_points, read_polygon
from .imaging.statistics import share
from .imaging.values import InputError, integer, rounded, value_range
from .intake import native_reason
from .result import Reading, source_coordinates


def point_read(src, raw):
    detector = src.detector
    x = integer(raw.get("x"), "Source column", 0, src.placement.width - 1)
    y = integer(raw.get("y"), "Source row", 0, src.placement.height - 1)
    reason = native_reason(detector.reason[y, x])
    valid = reason == "measured"
    radius = integer(raw.get("aperture", 3), "Point reading radius", 0, 30)
    neighbourhood = inspect_point(detector, x, y, radius)
    return {
        **src.placement.position(x, y),
        "capture_id": src.id,
        "capture": src.name,
        "measured": valid,
        "reason": reason,
        "rgb": detector.rgb[y, x].tolist() if valid else None,
        "luma": rounded(rgb_luma(detector.rgb[y, x]), 6) if valid else None,
        "aperture": {
            "radius": radius,
            "samples": neighbourhood["valid"],
            "requested": neighbourhood["requested"],
            "excluded": neighbourhood["excluded"],
            "median_rgb": neighbourhood["median_rgb"],
            "median_lab": neighbourhood["median_lab"],
            "mad_lab": neighbourhood["mad_lab"],
        },
    }


def selected_polygon(ctx):
    src = ctx.source
    vertices, mask = read_polygon(ctx.args.get("points"), src.detector.shape)
    return src, vertices, mask


def picture(src):
    return checker_raw(src.detector.rgb, src.detector.valid)


def marked(src, original=None):
    image = picture(src) if original is None else original
    return Image.fromarray(image)


def source_properties(src):
    return {
        "coverage": src.item["source"]["support"],
        "native_area_per_cell_mm2": rounded(src.placement.pixel_area, 8),
    }


def region_read(ctx):
    src, vertices, domain = selected_polygon(ctx)
    frame = src.detector
    evidence = domain & frame.valid
    counted = int(domain.sum())
    if counted == 0:
        raise InputError("The polygon has no native pixel centres.")
    observed = int(evidence.sum())
    pixels = frame.rgb[evidence]
    median = np.median(pixels, axis=0) if observed else None
    lights = rgb_luma(pixels) if observed else []
    rows = []
    for code in range(4):
        number = np.count_nonzero(domain & (frame.reason == code))
        rows.append({
            "evidence": native_reason(code), "pixels": int(number),
            "area_mm2": rounded(number * src.placement.pixel_area, 4),
        })
    image = decorate_layer(picture(src), evidence, (109, 202, 178))
    image = decorate_layer(image, domain & ~evidence, (246, 178, 89))
    total = observed * src.placement.pixel_area
    return Reading(
        "Surface region",
        "Area uses the entered axial and circumferential scales. Transparent and independently masked samples are counted separately.",
        {
            "selected_pixels": counted, "measured_pixels": observed,
            "measured_percent": rounded(observed * 100 / counted, 3), "measured_area_mm2": rounded(total, 4),
            "median_srgb": median, "median_linear_luma": rounded(np.median(lights), 6) if observed else None,
        },
        rows, ("evidence", "pixels", "area_mm2"), image,
        {"region": domain, "measured": evidence, "source_reasons": frame.reason},
        source_coordinates(src), {"vertices": vertices.tolist(), **source_properties(src)},
    )


@dataclass
class Line:
    xy: np.ndarray
    distance: np.ndarray

    def intervals(self):
        if len(self.distance) < 2:
            return np.array([0, 0], dtype=float)
        return np.concatenate(([0.0], (self.distance[1:] + self.distance[:-1]) * .5, [self.distance[-1]]))


def native_line(src, vertices, pitch):
    xs = []
    segments = []
    distance_offset = 0.0
    for start, end in zip(vertices[:-1], vertices[1:], strict=True):
        length = src.placement.physical_distance(start, end)
        if length <= 1e-8:
            continue
        n = int(np.ceil(length / pitch))
        if n > 1800 or sum(len(chunk) for chunk in xs) + n > 1800:
            raise InputError("Use a coarser pitch to stay below 1,800 transect positions.")
        u = np.linspace(0, 1, n + 1)
        if xs:
            u = u[1:]
        xs.append(start + u[:, None] * (end - start))
        segments.append(distance_offset + u * length)
        distance_offset += length
    if not xs:
        raise InputError("Draw a trace with two different positions.")
    return Line(np.concatenate(xs), np.concatenate(segments))


def nearest_reason(frame, xy):
    x = np.clip(np.rint(xy[:, 0]).astype(int), 0, frame.shape[1] - 1)
    y = np.clip(np.rint(xy[:, 1]).astype(int), 0, frame.shape[0] - 1)
    return [native_reason(code) for code in frame.reason[y, x]]


def trace_states(src, line):
    frame = src.detector
    x, y = line.xy.T
    rgb, has = sample_grid(frame.rgb, frame.valid, x, y)
    rgb = np.rint(rgb).astype(np.uint8)
    reasons = np.array(nearest_reason(frame, line.xy), dtype=object)
    reasons[has] = "measured"
    reasons[~has & (reasons == "measured")] = "neighbour-unmeasured"
    return rgb, has, reasons


def trace_drawing(src, line, support):
    image = marked(src)
    draw = ImageDraw.Draw(image)
    measured, unknown = (87, 224, 194), (247, 168, 83)
    for i, (a, b) in enumerate(zip(line.xy[:-1], line.xy[1:], strict=True)):
        draw.line([tuple(a), tuple(b)], fill=measured if support[i] and support[i + 1] else unknown, width=2)
    for point in (line.xy[0], line.xy[-1]):
        x, y = point.tolist()
        draw.ellipse((x-3, y-3, x+3, y+3), outline=(245, 247, 239), width=1)
    return np.array(image)


def interval_rows(line, support):
    cuts = line.intervals()
    rows = []
    i = 0
    for exists, group in groupby(support):
        length = len(list(group))
        rows.append({
            "evidence": "measured" if exists else "unseen",
            "from_mm": rounded(cuts[i], 6),
            "to_mm": rounded(cuts[i + length], 6),
            "length_mm": rounded(cuts[i + length] - cuts[i], 6),
            "samples": length,
        })
        i += length
    return rows


def transect(ctx):
    src = ctx.source
    vertices = image_points(ctx.args.get("trace"), src.detector.shape, "Trace", 2, 18)
    pitch = value_range(ctx.args.get("sample_pitch_mm", min(src.placement.axial_mm_per_px,
                                                            src.placement.arc_mm_per_px)), "Sample pitch (mm)", .03, 30)
    line = native_line(src, vertices, pitch)
    rgb, support, reasons = trace_states(src, line)
    light = rgb_luma(rgb)
    rows = []
    for i, ((x, y), length, valid) in enumerate(zip(line.xy, line.distance, support, strict=True)):
        rows.append({
            "sample": i + 1, "distance_mm": rounded(length, 4), **src.placement.position(x, y),
            "evidence": reasons[i], "rgb": rgb[i].tolist() if valid else None,
            "linear_luma": rounded(light[i], 6) if valid else None,
        })
    intervals = interval_rows(line, support)
    known = sum(r["length_mm"] for r in intervals if r["evidence"] == "measured")
    return Reading(
        "Surface transect",
        "A trace follows the calibrated wall, with interpolation restricted to supported original neighbours. Gaps separate physical intervals.",
        {"length_mm": rounded(line.distance[-1], 4), "measured_length_mm": rounded(known, 4),
         "unseen_length_mm": rounded(max(0, line.distance[-1] - known), 4),
         "measured_positions": int(support.sum()), "total_positions": len(rows), "visibility_intervals": len(intervals)},
        rows,
        ("sample", "distance_mm", "station_mm", "clock_deg", "source_x", "source_y", "evidence", "rgb", "linear_luma"),
        trace_drawing(src, line, support), {}, source_coordinates(src),
        {"intervals": intervals, "vertices": vertices.tolist()},
    )


@dataclass(frozen=True)
class JointField:
    window: np.ndarray
    target: int
    half_width: int
    minimum_notch: float
    central_rows: int
    shoulder_pixels: int

    @classmethod
    def parse(cls, ctx):
        src = ctx.source
        _, selection = read_polygon(ctx.args.get("points"), src.detector.shape)
        x = integer(ctx.args.get("joint_column", src.placement.width // 2),
                    "Expected joint column", 0, src.placement.width - 1)
        span = integer(ctx.args.get("half_width_px", 42), "Joint search half-width", 3, 75)
        _min = value_range(ctx.args.get("minimum_notch", .029), "Minimum linear light drop", .004, .80)
        band = integer(ctx.args.get("half_band_rows", 1), "Rows either side of each station", 0, 5)
        reach = value_range(ctx.args.get("shoulder_mm", 2.8), "Evidence shoulder spacing (mm)", .2, 30)
        pixels = max(3, min(21, int(round(reach / src.placement.axial_mm_per_px))))
        return cls(selection, x, span, _min, band, pixels)


def row_candidates(frame, joint, y, light):
    height, width = frame.shape
    top = max(0, y - joint.central_rows)
    bottom = min(height, y + joint.central_rows + 1)
    left = max(0, joint.target - joint.half_width)
    right = min(width, joint.target + joint.half_width + 1)
    measured = (frame.valid & joint.window)[top:bottom, left:right]
    support = measured.all(axis=0)
    local = np.mean(light[top:bottom, left:right], axis=0)
    candidates = []
    gap = joint.shoulder_pixels
    for index in range(gap, right - left - gap):
        if not support[index-gap:index+gap+1].all():
            continue
        centre = local[index]
        if not local[index - 1] >= centre <= local[index + 1]:
            continue
        if local[index - 1] == centre == local[index + 1]:
            continue
        extent = max(2, gap // 3)
        shoulders = min(np.mean(local[index-gap:index-gap+extent]), np.mean(local[index+gap-extent+1:index+gap+1]))
        drop = float(shoulders - centre)
        if drop >= joint.minimum_notch:
            candidates.append((left + index, drop))
    candidates.sort(key=lambda hit: (-hit[1], abs(hit[0] - joint.target), hit[0]))
    return support, candidates


def joint_read(ctx):
    src = ctx.source
    spec = JointField.parse(ctx)
    frame = src.detector
    image = marked(src)
    draw = ImageDraw.Draw(image)
    rows = []
    light = rgb_luma(frame.rgb)
    step = integer(ctx.args.get("row_step", 5), "Station interval in source rows", 1, 30)
    mask = np.zeros(frame.shape, dtype=bool)
    picked = []
    for y in range(0, frame.shape[0], step):
        if not spec.window[y, :].any():
            continue
        support, candidates = row_candidates(frame, spec, y, light)
        strongest = candidates[0] if candidates else None
        if strongest:
            x, drop = strongest
            pick = src.placement.position(x, y)
            picked.append(pick["station_mm"])
            mask[y, x] = True
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(98, 234, 175))
        else:
            x, drop = None, None
            pick = src.placement.position(spec.target, y)
            draw.point((spec.target, y), fill=(247, 176, 87))
        rows.append({
            "source_y": y, "source_x": x, "clock_deg": pick["clock_deg"],
            "station_mm": pick["station_mm"] if strongest else None,
            "eligible_columns": int(support.sum()), "notch_count": len(candidates),
            "notch_luma": rounded(drop, 6) if drop is not None else None,
            "state": "observed" if strongest else ("ambiguous support" if support.sum() < 2 * spec.shoulder_pixels + 1 else "no notch"),
            "other_native_columns": [x for x, _ in candidates[1:6]],
        })
    median = rounded(np.median(picked), 4) if picked else None
    return Reading(
        "Joint cross-sections",
        "Rows are evaluated independently on one image. A notch requires real support for its centre and both shoulders.",
        {"row_stations": len(rows), "joint_rows": len(picked), "median_station_mm": median,
         "source_column": spec.target, "minimum_light_drop": spec.minimum_notch},
        rows, ("source_y", "source_x", "clock_deg", "station_mm", "eligible_columns",
               "notch_count", "notch_luma", "state", "other_native_columns"),
        np.array(image), {"joint_points": mask, "selection": spec.window}, source_coordinates(src),
    )


def surface_components(ctx, *, reflex=False):
    src, _, selection = selected_polygon(ctx)
    detector = src.detector
    plane = rgb_luma(detector.rgb)
    measured = detector.valid & selection
    low = value_range(ctx.args.get("light_threshold", .77 if reflex else .11), "Linear light threshold", .001, .99)
    min_size = integer(ctx.args.get("minimum_pixels", 7), "Smallest native footprint", 1, 2000)
    if reflex:
        color_range = (detector.rgb.max(axis=2).astype(float) - detector.rgb.min(axis=2)) / 255
        color_limit = value_range(ctx.args.get("color_limit", .12), "Maximum channel spread", .01, 1)
        candidate = measured & (plane >= low) & (color_range <= color_limit)
    else:
        # A well-supported local baseline keeps naturally dark pipe material from being counted the same as a mark.
        support_count = median_filter(detector.valid.astype(np.uint8), size=5, mode="constant") == 1
        local = median_filter(plane, size=5, mode="nearest")
        candidate = measured & support_count & (local - plane >= low)
    structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    items, _ = label(candidate, structure)
    counts = np.bincount(items.flat)
    visible_edges = measured & ~binary_erosion(measured, structure)
    surface_pitch = (src.placement.arc_mm_per_px, src.placement.axial_mm_per_px)
    measure_clearance = distance_to_invalid(measured, sampling=surface_pitch)
    accepted = sorted((i for i in range(1, len(counts)) if counts[i] >= min_size),
                      key=lambda i: (-counts[i], i))
    include = np.zeros(len(counts), dtype=bool)
    include[accepted] = True
    kept = include[items]
    cells = find_objects(items)
    rows = []
    for i in accepted[:240]:
        ys, xs = cells[i - 1]
        neighbours = items[ys, xs] == i
        local_y, local_x = np.nonzero(neighbours)
        y, x = ys.start + local_y.mean(), xs.start + local_x.mean()
        edge = bool(np.any(visible_edges[ys, xs] & neighbours))
        clearance = measure_clearance[ys, xs][neighbours]
        rows.append({
            "candidate": i, **src.placement.position(x, y), "pixels": int(counts[i]),
            "area_mm2": rounded(int(counts[i]) * src.placement.pixel_area, 4),
            "median_luma": rounded(np.median(plane[ys, xs][neighbours]), 6),
            "median_clearance_mm": rounded(np.median(clearance), 4),
            "visible_boundary": "ends at support edge" if edge else "bounded inside support",
        })
    original = picture(src)
    image = decorate_layer(original, kept, (245, 188, 96) if reflex else (245, 133, 120))
    return Reading(
        "Reflection footprint" if reflex else "Local surface mark candidates",
        "Connected candidates are mapped on measured pixels. A footprint that reaches missing evidence has only its visible area measured.",
        {"observed_pixels": int(measured.sum()), "candidate_pixels": int(kept.sum()),
         "candidate_regions": len(accepted), "listed_regions": len(rows), "light_threshold": low,
         "fraction_of_measured_pixels": share(kept.sum(), measured.sum()),
         "candidate_area_mm2": rounded(kept.sum() * src.placement.pixel_area, 4)},
        rows, ("candidate", "source_x", "source_y", "station_mm", "clock_deg",
               "pixels", "area_mm2", "median_luma", "median_clearance_mm", "visible_boundary"),
        image, {"candidate": kept, "measured": measured, "labels": items},
        source_coordinates(src),
    )


def reflection(ctx):
    return surface_components(ctx, reflex=True)


def source_marker_table(ctx):
    src = ctx.source
    image = marked(src)
    draw = ImageDraw.Draw(image)
    existing = ctx.args["marker_snapshot"]
    rows = []
    for entry in existing:
        x, y = entry["x"], entry["y"]
        reading = point_read(src, {"x": int(round(x)), "y": int(round(y))})
        entry = {**entry, **src.placement.position(x, y),
                 "evidence": reading["reason"], "detector_rgb": reading["rgb"]}
        rows.append(entry)
        hue = (100, 216, 195) if reading["measured"] else (247, 182, 94)
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline=hue, width=2)
        draw.text((x + 6, y - 7), str(len(rows)), fill=hue)
    return Reading(
        "Named source markers",
        "Markers preserve their exact capture and physical position. Missing source has no RGB observation.",
        {"markers": len(rows), "measured_markers": sum(r["evidence"] == "measured" for r in rows)},
        rows, ("title", "category", "source_x", "source_y", "station_mm", "clock_deg",
               "evidence", "detector_rgb", "note"),
        np.array(image), {}, source_coordinates(src),
    )
