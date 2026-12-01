"""Inspection checks for the measured longitudinal and clockwise scales."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from PIL import ImageDraw

from .geometry import clock_label
from .imaging.colour import rgb_luma
from .imaging.spatial import image_points
from .imaging.values import InputError, integer, mapping, rounded, sequence, text_value, value_range
from .measure import marked
from .result import Reading, source_coordinates


@dataclass(frozen=True)
class Observation:
    index: int
    label: str
    start: np.ndarray
    end: np.ndarray
    length_mm: float
    support: float

    @property
    def vector(self):
        return self.end - self.start

    @property
    def length_px(self):
        return float(np.linalg.norm(self.vector))

    def drawing(self, pen, tone):
        pen.line([tuple(self.start), tuple(self.end)], fill=tone, width=2)
        for point in (self.start, self.end):
            x, y = point.tolist()
            pen.ellipse((x-3, y-3, x+3, y+3), fill=tone)
        pen.text((float(self.start[0]) + 6, float(self.start[1]) - 10),
                 self.label, fill=tone)


def observed_fraction(frame, a, b):
    scale = int(np.ceil(np.max(np.abs(b - a)) * 2))
    scale = min(max(3, scale + 1), 3600)
    positions = a + np.linspace(0, 1, scale)[:, None] * (b - a)
    xs = np.rint(positions[:, 0]).astype(int)
    ys = np.rint(positions[:, 1]).astype(int)
    return float(frame.valid[ys, xs].mean())


def parse_observations(src, raw):
    specs = sequence(raw, "Scale witness spans", 2, 14)
    observations = []
    for i, record in enumerate(specs, 1):
        fields = mapping(record, "Scale witness span")
        title = text_value(fields.get("label", f"Span {i}"), "Span label", 28)
        points = image_points(fields.get("line"), src.detector.shape, "Witness endpoints", 2, 2)
        a, b = points
        if np.linalg.norm(a - b) < 4:
            raise InputError("A length witness must span at least four source pixels.")
        unit = value_range(fields.get("millimetres"), "Known measured length (mm)", .05, 100000)
        samples = observed_fraction(src.detector, a, b)
        observations.append(Observation(i, title, a, b, unit, samples))
    return observations


def axis_fit(spans, initial, allowed):
    if len(spans) < 2:
        return None
    A = np.array([span.vector ** 2 for span in spans])
    v = np.array([span.length_mm ** 2 for span in spans])
    norm = np.max(A, axis=0)
    if np.any(norm == 0):
        return None
    normalized = A / norm
    if np.linalg.cond(normalized) > 30:
        return None
    contenders = []
    trials = [np.arange(len(spans))]
    trials.extend(np.asarray(take) for take in combinations(range(len(spans)), 2))
    for which in trials:
        calibrated, _, rank, _ = np.linalg.lstsq(normalized[which], v[which], rcond=None)
        if rank != 2 or np.any(calibrated <= 0):
            continue
        fit = np.sqrt(calibrated / norm)
        residuals = np.sqrt(A @ fit ** 2) - np.sqrt(v)
        consistent = np.abs(residuals) <= allowed
        if np.count_nonzero(consistent) < 2:
            continue
        distance = float(np.linalg.norm(np.log(fit / initial)))
        clipped_cost = np.minimum(np.abs(residuals), allowed)
        score = (-int(consistent.sum()), float(clipped_cost.sum()), distance)
        contenders.append((score, consistent))
    if not contenders:
        return None
    score, keep = min(contenders, key=lambda item: item[0])
    coefficients, _, rank, _ = np.linalg.lstsq(normalized[keep], v[keep], rcond=None)
    if rank != 2 or np.any(coefficients <= 0):
        return None
    proposal = np.sqrt(coefficients / norm)
    error = np.sqrt(A @ proposal ** 2) - np.sqrt(v)
    return proposal, error, np.abs(error) <= allowed


def default_spans(src):
    p = src.placement
    cx, cy = p.width // 2, p.height // 2
    x_min, x_max = int(.2 * p.width), int(.74 * p.width)
    y_min, y_max = int(.24 * p.height), int(.77 * p.height)
    spans = [
        ("Axial marks", [[x_min, cy], [x_max, cy]]),
        ("Clock marks", [[cx, y_min], [cx, y_max]]),
        ("Diagonal control", [[x_min, y_min], [x_max, y_max]]),
    ]
    if not src.item["geometry"]["synthetic"]:
        raise InputError("Enter the independent measured distances for this photograph.")
    return [{"label": label, "line": line, "millimetres": p.physical_distance(*line)}
            for label, line in spans]


def compare_scale(ctx):
    src = ctx.source
    fields = ctx.args
    raw = fields["spans"] if "spans" in fields else default_spans(src)
    anchors = parse_observations(src, raw)
    required = value_range(fields.get("minimum_visible", .95), "Required portion visible", .5, 1)
    tolerance = value_range(fields.get("residual_mm", .75), "Scale witness error tolerance (mm)", .02, 40)
    current = np.array([src.placement.axial_mm_per_px, src.placement.arc_mm_per_px])
    eligible = [row for row in anchors if row.support >= required]
    result = axis_fit(eligible, current, tolerance)
    estimate = None if result is None else result[0]
    accepted = {}
    if result is not None:
        for anchor, error, kept in zip(eligible, result[1], result[2], strict=True):
            accepted[anchor.index] = (error, kept)
    source = marked(src)
    draw = ImageDraw.Draw(source)
    rows = []
    for item in anchors:
        old = float(np.linalg.norm(item.vector * current))
        alternative = None if estimate is None else float(np.linalg.norm(item.vector * estimate))
        if item.support < required:
            tone, supported = (244, 162, 92), "unseen span"
        elif item.index in accepted and not accepted[item.index][1]:
            tone, supported = (237, 134, 112), "outside fit"
        else:
            tone, supported = (102, 220, 185), "usable witness"
        item.drawing(draw, tone)
        rows.append({
            "name": item.label, "witness_mm": item.length_mm, "source_length_px": rounded(item.length_px, 5),
            "from_xy": item.start.tolist(), "to_xy": item.end.tolist(),
            "current_length_mm": rounded(old, 5), "current_difference_mm": rounded(old - item.length_mm, 5),
            "check_length_mm": rounded(alternative, 5) if alternative is not None else None,
            "percent_visible": rounded(item.support * 100, 3), "state": supported,
        })
    return Reading(
        "Physical scale witness",
        "Independent lengths test longitudinal and circumferential calibration. This reading records a proposal while retaining the original placement.",
        {
            "witness_spans": len(anchors), "supported_spans": len(eligible), "fit_witnesses": sum(v[1] for v in accepted.values()),
            "current_axial_mm_per_px": rounded(current[0], 7), "current_wall_mm_per_px": rounded(current[1], 7),
            "suggested_axial_mm_per_px": rounded(estimate[0], 7) if estimate is not None else None,
            "suggested_wall_mm_per_px": rounded(estimate[1], 7) if estimate is not None else None,
            "disposition": "usable two-axis check" if estimate is not None else "insufficient measured directions",
        },
        rows, ("name", "witness_mm", "source_length_px", "current_length_mm", "current_difference_mm",
               "check_length_mm", "percent_visible", "state", "from_xy", "to_xy"),
        np.array(source), {}, source_coordinates(src), {"reference_lengths": raw},
    )


def _tool_markers(ctx):
    data = ctx.args.get("points_reference")
    src = ctx.source
    if data is None:
        p = src.placement
        data = [[p.width * .32, p.height * .29], [p.width * .72, p.height * .68]]
    return image_points(data, src.detector.shape, "Independent observed edges", 2, 16)


def measured_distances(ctx):
    src = ctx.source
    points = _tool_markers(ctx)
    p = src.placement
    rows = []
    drawing = marked(src)
    pen = ImageDraw.Draw(drawing)
    for index, a in enumerate(points[:-1], 1):
        b = points[index]
        if np.linalg.norm(b - a) < 1e-7:
            continue
        valid_fraction = observed_fraction(src.detector, a, b)
        x0, clock0 = p.physical(*a)
        x1, clock1 = p.physical(*b)
        delta = (b - a)[1] * p.arc / p.height * (-1 if p.reverse_clock else 1)
        distance = p.physical_distance(a, b)
        axial = float(x1 - x0)
        arc = float(delta * p.circumference / 360)
        chord = float(2 * (p.circumference / (2 * np.pi)) * np.sin(abs(np.radians(delta)) / 2))
        rows.append({
            "span": index, "from_clock": clock_label(clock0), "to_clock": clock_label(clock1),
            "from_station_mm": rounded(x0, 5), "to_station_mm": rounded(x1, 5),
            "along_wall_mm": rounded(distance, 5), "axial_difference_mm": rounded(axial, 5),
            "signed_circumferential_mm": rounded(arc, 5), "cross_section_chord_mm": rounded(chord, 5),
            "visible_percent": rounded(valid_fraction * 100, 3),
            "endpoints_confirmed": bool(np.all(src.detector.valid[
                np.rint([a[1], b[1]]).astype(int), np.rint([a[0], b[0]]).astype(int)
            ])),
        })
        color = (93, 220, 191) if valid_fraction == 1 else (241, 169, 91)
        pen.line([tuple(a), tuple(b)], fill=color, width=2)
        pen.text((float(a[0]) + 4, float(a[1]) + 6), str(index), fill=color)
    if not rows:
        raise InputError("The indicated distances need at least two different positions.")
    return Reading(
        "Wall and chord dimensions",
        "Each span reports its distance along the calibrated wall and its cross-sectional chord. Source visibility is retained with the geometry.",
        {"spans": len(rows), "fully_observed_spans": sum(row["visible_percent"] == 100 for row in rows),
         "circumference_mm": rounded(p.circumference, 4)},
        rows, tuple(rows[0]), np.array(drawing), {}, source_coordinates(src), {"source_points": points.tolist()},
    )


def calibration_crop(ctx):
    src = ctx.source
    frame = src.detector
    raw = ctx.args
    width, height = src.placement.width, src.placement.height
    left = integer(raw.get("left", width // 4), "Crop left", 0, width - 2)
    top = integer(raw.get("top", height // 4), "Crop top", 0, height - 2)
    right = integer(raw.get("right", width * 3 // 4), "Crop right", left + 1, width - 1)
    bottom = integer(raw.get("bottom", height * 3 // 4), "Crop bottom", top + 1, height - 1)
    x = np.arange(left, right + 1)
    y = np.arange(top, bottom + 1)
    original = frame.rgb[top:bottom+1, left:right+1]
    support = frame.valid[top:bottom+1, left:right+1]
    excluded = frame.reason[top:bottom+1, left:right+1]
    image = np.dstack((original, (support * 255).astype(np.uint8)))
    stations, _ = src.placement.physical(x, 0)
    _, rotation = src.placement.physical(0, y)
    readable = rgb_luma(original)
    rows = []
    for index, offset in enumerate(y):
        valid = support[index]
        rows.append({
            "source_row": int(offset), "clock_deg": rounded(rotation[index], 5),
            "measured_pixels": int(valid.sum()), "masked_pixels": int((~valid).sum()),
            "median_luma": rounded(np.median(readable[index][valid]), 6) if valid.any() else None,
        })
    coordinates = {"kind": "crop", "capture_id": src.id, "left": left, "top": top, "width": len(x), "height": len(y)}
    return Reading(
        "Native crop with wall scale",
        "Original detector rows and columns are retained. The crop carries a separate support raster and its source offset.",
        {"columns": len(x), "rows": len(y), "measured_pixels": int(support.sum()),
         "first_station_mm": rounded(stations[0], 5), "last_station_mm": rounded(stations[-1], 5),
         "measured_mm2": rounded(support.sum() * src.placement.pixel_area, 4)},
        rows, tuple(rows[0]), image, {"native_rgb": original, "support": support, "source_reason": excluded},
        coordinates, {"source_box": [left, top, right + 1, bottom + 1]},
    )
