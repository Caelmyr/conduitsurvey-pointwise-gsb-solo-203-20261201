"""Joint versus sleeve-shoulder review sheets and repeat displacement verification.

One review sheet tracks two distinct native dark lines on the same original:
the moving joint and the fixed sleeve shoulder.  A repeat check reuses the saved
sheet and fits one station zero offset (from shoulder pairs) and one directed
joint displacement (from joint pairs) instead of re-zeroing each row.
"""

from dataclasses import dataclass

import numpy as np
from PIL import ImageDraw

from .geometry import signed_angle
from .imaging.colour import rgb_luma
from .imaging.spatial import image_points
from .imaging.values import InputError, rounded, value_range
from .measure import marked, row_candidates
from .result import Reading, source_coordinates

NOTCH = .021
SHOULDER_MM = 2.8
JUMP_MM = 2.0
ZERO_LIMIT_MM = 4.0
SHIFT_LIMIT_MM = 6.0
PAIR_TOLERANCE_MM = 1.0
VERDICT_BAND_MM = 1.25
JOINT = "joint"
SHOULDER = "shoulder"
TRACK_ORDER = (JOINT, SHOULDER)


@dataclass(frozen=True)
class ReviewSpec:
    joint_click: tuple
    shoulder_click: tuple
    station_start: float
    station_end: float
    clock_start: float
    clock_end: float
    clock_step: float
    minimum_notch: float
    shoulder_mm: float
    jump_mm: float

    @classmethod
    def parse(cls, shape, end_station, args):
        points = image_points(args.get("points"), shape, "Joint and shoulder points", 2, 2)
        station0 = value_range(args.get("station_start_mm", 611.0), "First station", 0, end_station + 1)
        station1 = value_range(args.get("station_end_mm", 642.0), "Last station", station0 + 1, end_station + 1)
        clock0 = value_range(args.get("clock_start_deg", 318.0), "First clock", 0, 360) % 360
        clock1 = value_range(args.get("clock_end_deg", 356.0), "Last clock", 0, 360) % 360
        step = value_range(args.get("clock_step_deg", 2.0), "Clock step", .25, 20.0)
        span = (clock1 - clock0) % 360
        if span < step:
            raise InputError("The clock range must contain at least one clock step.")
        notch = value_range(args.get("minimum_notch", NOTCH), "Minimum linear light drop", .004, .80)
        shoulder = value_range(args.get("shoulder_mm", SHOULDER_MM), "Evidence shoulder spacing (mm)", .2, 30)
        jump = value_range(args.get("continuity_jump_mm", JUMP_MM), "Continuity jump (mm)", .2, 12)
        return cls(tuple(points[0]), tuple(points[1]), station0, station1, clock0,
                   (clock0 + span) % 360, step, notch, shoulder, jump)

    @property
    def clocks(self):
        count = int(round((self.clock_end - self.clock_start) / self.clock_step)) + 1
        return np.round(self.clock_start + np.arange(count) * self.clock_step, 6) % 360


def shoulder_pixels(src, spec):
    return max(3, min(21, int(round(spec.shoulder_mm / src.placement.axial_mm_per_px))))


def station_band(src, spec):
    place = src.placement
    xs = np.arange(place.width)
    stations, _ = place.physical(xs.astype(float), np.full(place.width, 0.0))
    cols = np.nonzero((stations >= spec.station_start) & (stations <= spec.station_end))[0]
    if len(cols) < 2 * shoulder_pixels(src, spec) + 1:
        raise InputError("The station band does not cover enough measured columns.")
    window = np.zeros(src.detector.shape, dtype=bool)
    window[:, cols] = True
    return cols, window


def field(window, gap, target, half_width, notch):
    class Engine:
        pass
    engine = Engine()
    engine.window = window
    engine.shoulder_pixels = gap
    engine.target = target
    engine.half_width = half_width
    engine.minimum_notch = notch
    engine.central_rows = 1
    return engine


def native_rows(src, spec, window, gap, *, lo=None, hi=None):
    """Nearest native detector row for each requested clock; missing rows stay open."""
    place = src.placement
    ys = np.arange(place.height)
    _, row_clocks = place.physical(np.full(place.height, place.width // 2, float), ys.astype(float))
    light = rgb_luma(src.detector.rgb)
    if lo is None:
        cols = np.nonzero(window.any(axis=0))[0]
        lo, hi = int(cols[0]), int(cols[-1])
    engine = field(window, gap, (lo + hi) // 2, hi - (lo + hi) // 2, spec.minimum_notch)
    rows = {}
    for clock in spec.clocks:
        y = int(np.argmin(np.abs(signed_angle(row_clocks - clock))))
        support, candidates = row_candidates(src.detector, engine, y, light)
        rows[float(clock)] = {
            "row": y, "clock": float(row_clocks[y]), "candidates": candidates,
            "eligible_columns": int(support.sum()),
        }
    return rows, light


def _nearest_candidate(src, entry, station, radius_mm):
    place = src.placement
    hits = []
    for x, drop in entry["candidates"]:
        found = place.position(x, entry["row"])["station_mm"]
        if abs(found - station) <= radius_mm:
            hits.append((abs(found - station), x, found, drop))
    if not hits:
        return None
    _, x, found, drop = min(hits, key=lambda item: item[0])
    return {"source_x": int(x), "source_y": int(entry["row"]), "station_mm": found,
            "clock_deg": entry["clock"], "notch_luma": rounded(drop, 6)}


def track_lines(src, spec, rows):
    """Seed both tracks at the clicked clock and propagate continuity each way."""
    place = src.placement
    seed_clocks = [place.position(x, y)["clock_deg"] for x, y in (spec.joint_click, spec.shoulder_click)]
    if abs(signed_angle(seed_clocks[0] - seed_clocks[1])) > spec.clock_step * .5:
        raise InputError("Click the joint and the sleeve shoulder at the same clock position.")
    target_clocks = list(rows)
    seed_clock = min(target_clocks, key=lambda clock: abs(signed_angle(clock - seed_clocks[0])))
    seed_entry = rows[seed_clock]
    seeds = {}
    for name, click in zip(TRACK_ORDER, (spec.joint_click, spec.shoulder_click), strict=True):
        seed_station = place.position(*click)["station_mm"]
        picked = _nearest_candidate(src, seed_entry, seed_station, spec.jump_mm)
        if picked is None:
            raise InputError(f"No notch meeting the light-drop and shoulder rules sits at the {name} click.")
        seeds[name] = picked
    if abs(seeds[JOINT]["station_mm"] - seeds[SHOULDER]["station_mm"]) < spec.shoulder_mm:
        raise InputError("The two clicks resolve to one notch; keep joint and sleeve shoulder separate.")

    tracks = {name: {} for name in TRACK_ORDER}

    def propagate(name, picked, direction):
        last = picked["station_mm"]
        ordered = target_clocks[target_clocks.index(seed_clock) + 1:] if direction > 0 \
            else list(reversed(target_clocks[:target_clocks.index(seed_clock)]))
        for clock in ordered:
            hit = _nearest_candidate(src, rows[clock], last, spec.jump_mm)
            if hit is None:
                continue
            tracks[name][float(clock)] = hit
            last = hit["station_mm"]

    for name, picked in seeds.items():
        tracks[name][float(seed_clock)] = picked
        propagate(name, picked, 1)
        propagate(name, picked, -1)
    return float(seed_clock), seeds, tracks


def adopt_arc(spec, seed_clock, tracks):
    """Longest consecutive dual-line run containing the clicked clock; gaps never join."""
    clocks = list(spec.clocks)
    dual = [clock for clock in clocks
            if tracks[JOINT].get(float(clock)) and tracks[SHOULDER].get(float(clock))]
    if seed_clock not in dual:
        raise InputError("The clicked clock has no supported joint and shoulder pair.")
    runs, current = [], []
    for clock in clocks:
        if clock in dual:
            current.append(float(clock))
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    chosen = next(run for run in runs if seed_clock in run)
    alternatives = [
        {"from_clock": run[0], "to_clock": run[-1], "stations": len(run),
         "sweep_deg": rounded(run[-1] - run[0], 3), "contains_clicked_clock": seed_clock in run}
        for run in runs if run is not chosen
    ]
    return chosen, alternatives


def camera_audit(pipe, loader, source, spec, adopted, tracks):
    """Which other captures can independently verify the adopted arc on their own."""
    report = []
    for item in pipe["captures"]:
        if item["id"] == source.id or item["geometry"]["role"] == "reference":
            continue
        other = loader(pipe, item)
        place = other.placement
        gap = shoulder_pixels(other, spec)
        light = rgb_luma(other.detector.rgb)
        joint_seen, shoulder_seen, missing = [], [], []
        joint_miss = shoulder_miss = outside = 0
        for clock in adopted:
            j0 = tracks[JOINT][float(clock)]["station_mm"]
            s0 = tracks[SHOULDER][float(clock)]["station_mm"]
            jx, jy = place.detector(j0, clock)
            sx, sy = place.detector(s0, clock)
            if not (0 <= jx <= place.width - 1 and 0 <= sx <= place.width - 1
                    and 0 <= jy <= place.height - 1 and 0 <= sy <= place.height - 1):
                outside += 1
                missing.append({"clock_deg": float(clock), "reason": "outside camera field"})
                continue
            row = light[int(round(jy))]
            for centre, half, seen in ((j0, SHIFT_LIMIT_MM, joint_seen), (s0, ZERO_LIMIT_MM, shoulder_seen)):
                x, y = place.detector(centre, clock)
                px = int(np.ceil(half / place.axial_mm_per_px)) + 1
                lo = max(gap, int(round(x)) - px)
                hi = min(place.width - 1 - gap, int(round(x)) + px)
                found = None
                for cand in range(lo, hi + 1):
                    if not other.detector.valid[int(round(y)), cand - gap:cand + gap + 1].all():
                        continue
                    if not row[cand - 1] >= row[cand] <= row[cand + 1]:
                        continue
                    if row[cand - 1] == row[cand] == row[cand + 1]:
                        continue
                    extent = max(2, gap // 3)
                    shoulders = min(np.mean(row[cand - gap:cand - gap + extent]),
                                    np.mean(row[cand + gap - extent + 1:cand + gap + 1]))
                    drop = float(shoulders - row[cand])
                    station = place.position(cand, int(round(y)))["station_mm"]
                    if drop >= spec.minimum_notch and abs(station - centre) <= half \
                            and (found is None or drop > found[1]):
                        found = (station, drop)
                if found:
                    seen.append(float(clock))
                elif centre is j0:
                    joint_miss += 1
                else:
                    shoulder_miss += 1
            if float(clock) not in joint_seen or float(clock) not in shoulder_seen:
                reason = "no supported notch" if not outside else "outside camera field"
                if float(clock) not in [m["clock_deg"] for m in missing]:
                    missing.append({"clock_deg": float(clock), "reason": reason})
        full = len(joint_seen) == len(adopted) and len(shoulder_seen) >= 2
        report.append({
            "capture_id": item["id"], "capture": item["geometry"]["title"],
            "role": item["geometry"]["role"],
            "station_start_mm": rounded(place.start, 3), "station_end_mm": rounded(place.end, 3),
            "clock_from_deg": rounded((place.centre_clock - place.arc / 2) % 360, 3),
            "clock_to_deg": rounded((place.centre_clock + place.arc / 2) % 360, 3),
            "axial_mm_per_px": rounded(place.axial_mm_per_px, 6),
            "joint_clocks": joint_seen, "shoulder_clocks": shoulder_seen,
            "joint_missing": joint_miss, "shoulder_missing": shoulder_miss,
            "outside_field_clocks": outside,
            "independent_verification": "full" if full else ("partial" if joint_seen or shoulder_seen else "none"),
            "missing": missing,
        })
    return report


def review_drawing(src, spec, adopted, seed_clock, tracks, rows):
    image = marked(src)
    draw = ImageDraw.Draw(image)
    joint_color, shoulder_color, miss_color = (98, 234, 175), (247, 176, 87), (232, 105, 105)
    for clock, entry in rows.items():
        y = entry["row"]
        j = tracks[JOINT].get(float(clock))
        s = tracks[SHOULDER].get(float(clock))
        if j:
            draw.ellipse((j["source_x"] - 3, y - 3, j["source_x"] + 3, y + 3), outline=joint_color, width=2)
        if s:
            draw.ellipse((s["source_x"] - 3, y - 3, s["source_x"] + 3, y + 3), outline=shoulder_color, width=2)
        if clock not in adopted and (j or s):
            x = (j or s)["source_x"]
            draw.line((x - 4, y - 4, x + 4, y + 4), fill=miss_color, width=2)
            draw.line((x - 4, y + 4, x + 4, y - 4), fill=miss_color, width=2)
    return np.array(image)


def joint_review(ctx):
    src = ctx.source
    spec = ReviewSpec.parse(src.detector.shape, src.placement.end, ctx.args)
    gap = shoulder_pixels(src, spec)
    cols, window = station_band(src, spec)
    rows, _ = native_rows(src, spec, window, gap, lo=int(cols[0]), hi=int(cols[-1]))
    seed_clock, seeds, tracks = track_lines(src, spec, rows)
    adopted, alternatives = adopt_arc(spec, seed_clock, tracks)
    audit = camera_audit(ctx.pipe, ctx.loader, src, spec, adopted, tracks)
    full_cameras = [row["capture"] for row in audit if row["independent_verification"] == "full"]
    table = []
    for clock in spec.clocks:
        entry = rows[float(clock)]
        for name in TRACK_ORDER:
            hit = tracks[name].get(float(clock))
            table.append({
                "clock_deg": float(clock), "native_row": entry["row"], "line": name,
                "in_adopted_arc": float(clock) in adopted,
                "source_x": hit["source_x"] if hit else None,
                "source_y": hit["source_y"] if hit else None,
                "station_mm": hit["station_mm"] if hit else None,
                "notch_luma": hit["notch_luma"] if hit else None,
                "state": "observed" if hit else "open - no supported notch",
                "eligible_columns": entry["eligible_columns"],
            })
    joint_points = np.zeros(src.detector.shape, dtype=bool)
    shoulder_points = np.zeros(src.detector.shape, dtype=bool)
    for clock in adopted:
        joint_points[tracks[JOINT][float(clock)]["source_y"], tracks[JOINT][float(clock)]["source_x"]] = True
        shoulder_points[tracks[SHOULDER][float(clock)]["source_y"], tracks[SHOULDER][float(clock)]["source_x"]] = True
    cameras = len(full_cameras)
    reason = (
        f"Adopted arc {adopted[0]:g}-{adopted[-1]:g} degrees is the longest continuous run with both native "
        f"lines supported at every clock and contains the clicked clock {seed_clock:g}. "
        f"{cameras} camera(s) can independently verify the whole arc: {', '.join(full_cameras) or 'none'}."
    )
    if any(row["independent_verification"] == "partial" for row in audit):
        partial = [row["capture"] for row in audit if row["independent_verification"] == "partial"]
        reason += " Keeping the longer arc costs whole-arc verification by: " + ", ".join(partial) + "."
    summary = {
        "clicked_clock_deg": seed_clock,
        "adopted_clock_start_deg": adopted[0], "adopted_clock_end_deg": adopted[-1],
        "adopted_stations": len(adopted), "adopted_sweep_deg": rounded(adopted[-1] - adopted[0], 3),
        "station_band_mm": [spec.station_start, spec.station_end],
        "minimum_light_drop": spec.minimum_notch, "shoulder_spacing_mm": spec.shoulder_mm,
        "joint_rows": sum(1 for clock in spec.clocks if tracks[JOINT].get(float(clock))),
        "shoulder_rows": sum(1 for clock in spec.clocks if tracks[SHOULDER].get(float(clock))),
        "full_verification_cameras": cameras,
    }
    return Reading(
        "Joint cross-section review",
        "Joint and sleeve shoulder are tracked as separate continuous native lines. Unsupported clocks break a "
        "line and are never bridged to the neighbouring notch. Only one dual-line arc is adopted.",
        summary, table,
        ("clock_deg", "native_row", "line", "in_adopted_arc", "source_x", "source_y",
         "station_mm", "notch_luma", "state", "eligible_columns"),
        review_drawing(src, spec, adopted, seed_clock, tracks, rows),
        {"joint_points": joint_points, "shoulder_points": shoulder_points, "selection": window},
        source_coordinates(src),
        {
            "spec": {
                "joint_click": list(spec.joint_click), "shoulder_click": list(spec.shoulder_click),
                "station_start_mm": spec.station_start, "station_end_mm": spec.station_end,
                "clock_start_deg": spec.clock_start, "clock_end_deg": spec.clock_end,
                "clock_step_deg": spec.clock_step, "minimum_notch": spec.minimum_notch,
                "shoulder_mm": spec.shoulder_mm, "continuity_jump_mm": spec.jump_mm,
            },
            "adopted_clocks": adopted, "seed_points": seeds, "alternative_arcs": alternatives,
            "camera_audit": audit, "selection_reason": reason,
        },
    )


def _subpixel_station(src, row_light, yi, centre_x, pixel_station):
    """Parabolic refinement of a dark-notch centre along the station axis, in mm."""
    place = src.placement
    if not (1 <= centre_x < len(row_light) - 1):
        return pixel_station
    left, middle, right = row_light[centre_x - 1], row_light[centre_x], row_light[centre_x + 1]
    denominator = left - 2 * middle + right
    if denominator <= 0:
        return pixel_station
    shift = 0.5 * (left - right) / denominator
    if not -0.5 < shift < 0.5:
        return pixel_station
    station, _ = place.physical(np.array([centre_x + shift], dtype=float), np.array([yi], dtype=float))
    return rounded(float(station[0]), 5)


def _repeat_hit(src, centre_station, clock, half_mm, gap, notch):
    place = src.placement
    x, y = place.detector(centre_station, clock)
    if not (gap <= x <= place.width - 1 - gap and 0 <= y <= place.height - 1):
        return None, "outside camera field"
    yi = int(round(y))
    px = int(np.ceil(half_mm / place.axial_mm_per_px)) + 1
    lo, hi = max(gap, int(round(x)) - px), min(place.width - 1 - gap, int(round(x)) + px)
    light = rgb_luma(src.detector.rgb)
    row = light[yi]
    best = None
    for cand in range(lo, hi + 1):
        if not src.detector.valid[yi, cand - gap:cand + gap + 1].all():
            continue
        if not row[cand - 1] >= row[cand] <= row[cand + 1]:
            continue
        if row[cand - 1] == row[cand] == row[cand + 1]:
            continue
        extent = max(2, gap // 3)
        shoulders = min(np.mean(row[cand - gap:cand - gap + extent]),
                        np.mean(row[cand + gap - extent + 1:cand + gap + 1]))
        drop = float(shoulders - row[cand])
        station = place.position(cand, yi)["station_mm"]
        if drop >= notch and abs(station - centre_station) <= half_mm and (best is None or drop > best[1]):
            best = (station, drop, cand)
    if best is None:
        return None, "no supported notch"
    station, drop, cand = best
    return {"station_mm": _subpixel_station(src, row, yi, cand, station),
            "notch_luma": rounded(drop, 6), "source_x": int(cand), "source_y": yi}, "observed"


def repeat_review_entry(ctx):
    if ctx.loader is None:
        raise InputError("Open this repeat check from a saved joint review sheet.")
    reading_id = ctx.args.get("review_reading_id")
    reading = ctx.loader(reading_id)
    if reading is None:
        raise InputError("Choose an existing joint cross-section review.")
    return repeat_review(ctx, reading)


def repeat_review(ctx, reading):
    if reading.get("operation") != "joint-review":
        raise InputError("Choose a saved Joint cross-section review to repeat.")
    src = ctx.source
    saved_spec = reading["extra"]["spec"]
    spec = ReviewSpec.parse(src.detector.shape, src.placement.end,
                            {**saved_spec, "points": [saved_spec["joint_click"], saved_spec["shoulder_click"]]})
    gap = shoulder_pixels(src, spec)
    adopted = [float(clock) for clock in reading["extra"]["adopted_clocks"]]
    pairs, shoulder_offsets, joint_deltas, missing = [], [], [], []
    for clock in adopted:
        j0 = next(row for row in reading["rows"] if row["clock_deg"] == clock and row["line"] == JOINT)
        s0 = next(row for row in reading["rows"] if row["clock_deg"] == clock and row["line"] == SHOULDER)
        shoulder, sreason = _repeat_hit(src, s0["station_mm"], clock, ZERO_LIMIT_MM, gap, spec.minimum_notch)
        joint, jreason = _repeat_hit(src, j0["station_mm"], clock, SHIFT_LIMIT_MM, gap, spec.minimum_notch)
        if shoulder:
            shoulder_offsets.append(s0["station_mm"] - shoulder["station_mm"])
        if joint:
            joint_deltas.append((clock, j0["station_mm"] - joint["station_mm"]))
        if not shoulder or not joint:
            missing.append({"clock_deg": clock,
                            "reason": "; ".join(x for x in (f"shoulder: {sreason}" if not shoulder else "",
                                                            f"joint: {jreason}" if not joint else "") if x),
                            "joint_original_station_mm": j0["station_mm"],
                            "shoulder_original_station_mm": s0["station_mm"]})
        pairs.append({
            "clock_deg": clock,
            "joint_original_station_mm": j0["station_mm"],
            "joint_repeat_station_mm": joint["station_mm"] if joint else None,
            "joint_source_x": joint["source_x"] if joint else None,
            "joint_source_y": joint["source_y"] if joint else None,
            "shoulder_original_station_mm": s0["station_mm"],
            "shoulder_repeat_station_mm": shoulder["station_mm"] if shoulder else None,
            "shoulder_source_x": shoulder["source_x"] if shoulder else None,
            "shoulder_source_y": shoulder["source_y"] if shoulder else None,
            "state": "paired" if joint and shoulder else ("joint only" if joint else
                      ("shoulder only" if shoulder else "unseen")),
        })
    if len(shoulder_offsets) < 2:
        zero = None
        zero_fit = "insufficient shoulder witnesses"
        shoulder_residuals = []
    else:
        # Shoulder is fixed: reading minus common zero offset must land on the original station.
        zero = float(np.median(shoulder_offsets))
        shoulder_residuals = [rounded(value - zero, 5) for value in shoulder_offsets]
        zero_fit = "common zero offset" if abs(zero) <= ZERO_LIMIT_MM and \
            max(abs(value) for value in shoulder_residuals) <= PAIR_TOLERANCE_MM \
            else "shoulder evidence rejects one common zero offset"
    if zero is None or not joint_deltas:
        displacement, residuals, verdict = None, [], "needs-revisit"
    else:
        raw_deltas = np.array([delta for _, delta in joint_deltas])  # original station minus repeat station
        displacement = float(np.median(raw_deltas - zero))
        residuals = [rounded(delta - zero - displacement, 5) for _, delta in joint_deltas]
        fit_bad = max(abs(value) for value in residuals) > PAIR_TOLERANCE_MM or abs(displacement) > SHIFT_LIMIT_MM
        if zero_fit != "common zero offset" or fit_bad:
            verdict = "rejected - re-align and re-shoot"
        else:
            corrected = raw_deltas - zero
            if np.all(np.abs(corrected) <= VERDICT_BAND_MM):
                verdict = "within tolerance"
            elif np.all(corrected > VERDICT_BAND_MM) or np.all(corrected < -VERDICT_BAND_MM):
                # Corrected = (original - repeat) - zero; positive means the repeat joint is at a lower station.
                direction = float(np.median(corrected))
                verdict = "exceeded - joint moved toward lower station" if direction > 0 \
                    else "exceeded - joint moved toward higher station"
            else:
                verdict = "needs-revisit"
    if missing and verdict.startswith(("needs-revisit", "rejected")):
        verdict += "; original positions marked for re-shoot"
    shoulder_iter = (row for row in pairs if row["shoulder_repeat_station_mm"] is not None)
    for row, residual in zip(shoulder_iter, shoulder_residuals):
        row["shoulder_residual_mm"] = residual
    for row, residual in zip((p for p in pairs if p["joint_repeat_station_mm"] is not None), residuals):
        row["joint_residual_mm"] = residual
    summary = {
        "review_reading": reading["title"], "adopted_stations": len(adopted),
        "shoulder_witness_pairs": len(shoulder_offsets), "joint_pairs": len(joint_deltas),
        "station_zero_offset_mm": rounded(zero, 5) if zero is not None else None,
        "joint_displacement_mm": rounded(displacement, 5) if displacement is not None else None,
        "pair_tolerance_mm": PAIR_TOLERANCE_MM, "verdict_band_mm": VERDICT_BAND_MM,
        "zero_offset_limit_mm": ZERO_LIMIT_MM, "displacement_limit_mm": SHIFT_LIMIT_MM,
        "verdict": verdict, "unseen_clocks": len(missing),
    }
    return Reading(
        "Repeat joint displacement",
        "One station zero offset is fixed from fixed sleeve-shoulder pairs, then one directed joint "
        "displacement is fitted over the whole arc. Positive values mean the repeat reads a lower station "
        "number. Rows are never zeroed individually and shoulders are never treated as joints. "
        "Gaps stay open and flag a re-shoot.",
        summary, pairs,
        ("clock_deg", "joint_original_station_mm", "joint_repeat_station_mm", "joint_source_x",
         "joint_source_y", "shoulder_original_station_mm", "shoulder_repeat_station_mm",
         "shoulder_source_x", "shoulder_source_y", "joint_residual_mm", "shoulder_residual_mm", "state"),
        None, {}, source_coordinates(src),
        {"review_reading_id": reading["id"], "zero_offset_fit": zero_fit,
         "missing_evidence": missing, "repeat_capture": src.name},
    )
