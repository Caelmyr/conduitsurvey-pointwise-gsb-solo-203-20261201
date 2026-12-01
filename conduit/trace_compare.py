"""Compare repeat photos along one calibrated wall trace without joining gaps."""

from dataclasses import dataclass
from itertools import groupby

import numpy as np
from PIL import Image, ImageDraw

from .geometry import project_wall
from .imaging.colour import rgb_luma
from .imaging.spatial import image_points
from .imaging.values import InputError, integer, rounded, value_range
from .measure import native_line
from .result import Reading


@dataclass(frozen=True)
class TracePhotograph:
    light: np.ndarray
    rgb: np.ndarray
    visible: np.ndarray
    x: np.ndarray
    y: np.ndarray
    source: object

    def point(self, index):
        if not self.visible[index]:
            return None
        return {
            "capture_id": self.source.id,
            "capture": self.source.name,
            "source_x": rounded(self.x[index], 5),
            "source_y": rounded(self.y[index], 5),
            "interpolated_rgb": self.rgb[index].tolist(),
        }


@dataclass(frozen=True)
class ComparisonTrace:
    band: object
    station: np.ndarray
    clock: np.ndarray
    first: TracePhotograph
    second: TracePhotograph

    @property
    def common(self):
        return self.first.visible & self.second.visible

    @property
    def change(self):
        return np.where(self.common, self.second.light - self.first.light, np.nan)

    def visibility(self):
        states = self.first.visible.astype(np.uint8) + self.second.visible.astype(np.uint8) * 2
        return states

    def point(self, index):
        return {
            "distance_mm": rounded(self.band.distance[index], 6),
            "station_mm": rounded(self.station[index], 6),
            "clock_deg": rounded(self.clock[index], 6),
            "first": self.first.point(index),
            "second": self.second.point(index),
            "linear_luma_change": rounded(self.change[index], 6),
        }


def _photo_at(source, station, clock):
    data, supported, x, y = project_wall(source.detector, source.placement, station, clock)
    codes = np.rint(data).astype(np.uint8)
    return TracePhotograph(
        np.where(supported, rgb_luma(codes), np.nan), codes,
        supported, x.astype(np.float32), y.astype(np.float32), source,
    )


def _trace(ctx):
    first, second = ctx.pair
    if first.item["geometry"]["role"] == "reference" or second.item["geometry"]["role"] == "reference":
        raise InputError("Choose two photographs of the same pipe wall or detail.")
    p = first.placement
    coords = image_points(ctx.args.get("trace"), first.detector.shape, "Native trace", 2, 18)
    step = value_range(ctx.args.get("sample_pitch_mm", min(p.axial_mm_per_px, p.arc_mm_per_px)),
                       "Trace pitch (mm)", .03, 35)
    path = native_line(first, coords, step)
    stations, clocks = first.placement.physical(path.xy[:, 0], path.xy[:, 1])
    return ComparisonTrace(path, stations, clocks, _photo_at(first, stations, clocks),
                           _photo_at(second, stations, clocks))


def _table(profile):
    rows = []
    for i, span in enumerate(profile.band.distance):
        a, b = profile.first, profile.second
        rows.append({
            "sample": i + 1, "distance_mm": rounded(span, 5),
            "station_mm": rounded(profile.station[i], 5), "clock_deg": rounded(profile.clock[i], 5),
            "first_luma": rounded(a.light[i], 6), "second_luma": rounded(b.light[i], 6),
            "second_less_first": rounded(profile.change[i], 6),
            "first_xy": [rounded(a.x[i], 4), rounded(a.y[i], 4)] if a.visible[i] else None,
            "second_xy": [rounded(b.x[i], 4), rounded(b.y[i], 4)] if b.visible[i] else None,
        })
    return rows


STATES = ("unseen in both", "first only", "second only", "common")


def _intervals(profile):
    breaks = profile.band.intervals()
    result = []
    cursor = 0
    for code, group in groupby(profile.visibility()):
        number = len(list(group))
        upper = cursor + number
        row = {
            "state": STATES[code], "from_mm": rounded(breaks[cursor], 5),
            "to_mm": rounded(breaks[upper], 5), "sample_count": number,
            "length_mm": rounded(breaks[upper] - breaks[cursor], 5),
        }
        result.append(row)
        cursor = upper
    return result


def _ticks(total):
    base = 10 ** np.floor(np.log10(total / 5))
    allowed = np.array([1, 2, 5, 10]) * base
    options = allowed[(total / allowed) <= 8]
    step = options[0] if len(options) else allowed[-1]
    return np.arange(0, total + 1e-7, step)


def _draw(profile):
    white = (246, 250, 247)
    ink = (40, 75, 73)
    muted = (93, 119, 113)
    grid = (213, 226, 222)
    first, second = (49, 143, 134), (187, 94, 67)
    image = Image.new("RGB", (880, 327), white)
    pen = ImageDraw.Draw(image)
    left, right, top, low = 70, 851, 28, 234
    total = float(profile.band.distance[-1])
    cuts = profile.band.intervals()
    x = left + (right - left) * profile.band.distance / total
    for level in np.linspace(0, 1, 5):
        y = low - (low - top) * level
        pen.line([(left, y), (right, y)], fill=grid, width=1)
        pen.text((33, y - 5), f"{level:.2f}", fill=muted)
    for station in _ticks(total):
        cx = left + (right - left) * station / total
        pen.line([(cx, top), (cx, low)], fill=grid)
        pen.text((cx - 10, low + 12), f"{station:g}", fill=muted)
    pen.text((right - 80, low + 30), "distance (mm)", fill=muted)
    colors = [(211, 218, 217), (159, 204, 223), (241, 194, 130), (129, 205, 177)]
    for index, status in enumerate(profile.visibility()):
        begin = left + (right - left) * cuts[index] / total
        end = left + (right - left) * cuts[index + 1] / total
        pen.rectangle((begin, 282, end, 292), fill=colors[int(status)])
    for reading, color, entry_x in [(profile.first, first, 76), (profile.second, second, 455)]:
        start = None
        for i, value in enumerate(reading.light):
            if reading.visible[i]:
                end = (float(x[i]), float(low - (low - top) * value))
                if start is None:
                    pen.ellipse((end[0] - 1, end[1] - 1, end[0] + 1, end[1] + 1), fill=color)
                else:
                    pen.line([start, end], fill=color, width=2)
                start = end
            else:
                start = None
        pen.line([(entry_x, 310), (entry_x + 18, 310)], fill=color, width=3)
        pen.text((entry_x + 25, 304), reading.source.name[:42], fill=ink)
    pen.text((16, 6), "Linear luminance", fill=ink)
    return np.array(image)


def compare_trace(ctx):
    probe = _trace(ctx)
    rows = _table(probe)
    intervals = _intervals(probe)
    areas = {name: rounded(sum(row["length_mm"] for row in intervals if row["state"] == name), 5)
             for name in STATES}
    changes = probe.change[probe.common]
    return Reading(
        "Repeat wall transect",
        "Both photos are sampled at the same physical positions. The chart leaves unobserved intervals open and the table links each supported value to its own original.",
        {"distance_mm": rounded(probe.band.distance[-1], 5), "samples": len(rows),
         "paired_samples": int(probe.common.sum()), "common_mm": areas["common"],
         "unseen_in_both_mm": areas["unseen in both"],
         "median_light_change": rounded(np.median(changes), 6) if changes.size else None},
        rows, tuple(rows[0]), _draw(probe), trace_layers(probe),
        {"kind": "trace-comparison", "capture_id": probe.first.source.id, "second": probe.second.source.id},
        {"visibility": intervals, "first_photo": probe.first.source.name, "second_photo": probe.second.source.name},
    )

def trace_layers(trace):
    distance = trace.band.distance[:, None]
    station = trace.station[:, None]
    clock = trace.clock[:, None]
    return {
        "distance_mm": distance, "station_mm": station, "clock_deg": clock,
        "first_xy": np.column_stack((trace.first.x, trace.first.y)),
        "second_xy": np.column_stack((trace.second.x, trace.second.y)),
        "first_rgb": trace.first.rgb,
        "second_rgb": trace.second.rgb,
        "first_visible": trace.first.visible[:, None],
        "second_visible": trace.second.visible[:, None],
        "change": trace.change[:, None],
    }


def sample_witness(reading, arrays, raw, fetch_original):
    number = integer(raw.get("sample"), "Trace sample", 1, arrays["distance_mm"].shape[0])
    index = number - 1
    location = {
        "sample": number,
        "distance_mm": rounded(arrays["distance_mm"][index, 0], 5),
        "station_mm": rounded(arrays["station_mm"][index, 0], 5),
        "clock_deg": rounded(arrays["clock_deg"][index, 0], 5),
        "difference": rounded(arrays["change"][index, 0], 6),
        "originals": [],
    }
    for i, side in enumerate(("first", "second")):
        capture = reading["sources"][i]
        entry = {"side": side, "capture": capture["title"], "capture_id": capture["id"], "native": None}
        if arrays[f"{side}_visible"][index, 0]:
            source_x, source_y = arrays[f"{side}_xy"][index]
            x, y = np.rint([source_x, source_y]).astype(int)
            entry.update(
                source_x=rounded(source_x, 5), source_y=rounded(source_y, 5),
                interpolated_rgb=arrays[f"{side}_rgb"][index].tolist(),
                native=fetch_original(capture["id"], {"x": int(x), "y": int(y)}),
            )
        location["originals"].append(entry)
    return location
