"""Clockwise pipe geometry and strictly supported sampling in source coordinates."""

from dataclasses import dataclass
from math import pi

import numpy as np
from scipy.ndimage import map_coordinates

from .imaging.values import InputError, mapping, rounded, value_range

GRID_LIMIT = 200000


def signed_angle(delta):
    return (np.asarray(delta) + 180) % 360 - 180


def clock_label(degrees):
    total_minutes = round(float(degrees) * 2) % 720
    hours, minutes = divmod(total_minutes, 60)
    return f"{hours or 12}:{minutes:02d}"


@dataclass(frozen=True)
class Placement:
    width: int
    height: int
    station: float
    axial_span: float
    centre_clock: float
    arc: float
    circumference: float
    reverse_axial: bool
    reverse_clock: bool

    @classmethod
    def from_item(cls, item, pipe):
        measure = item["geometry"]
        source = item["source"]
        return cls(
            source["width"], source["height"],
            measure["station_mm"], measure["axial_span_mm"], measure["clock_deg"],
            measure["arc_deg"], pi * pipe["diameter_mm"],
            measure["reverse_axial"], measure["reverse_clock"],
        )

    @property
    def axial_mm_per_px(self):
        return self.axial_span / self.width

    @property
    def arc_mm_per_px(self):
        return self.circumference * self.arc / (360 * self.height)

    @property
    def pixel_area(self):
        return self.axial_mm_per_px * self.arc_mm_per_px

    @property
    def start(self):
        return self.station - self.axial_span * .5

    @property
    def end(self):
        return self.station + self.axial_span * .5

    def physical(self, x, y):
        horizontal = (np.asarray(x) + .5) / self.width - .5
        vertical = (np.asarray(y) + .5) / self.height - .5
        station = self.station + horizontal * self.axial_span * (-1 if self.reverse_axial else 1)
        direction = (self.centre_clock + vertical * self.arc * (-1 if self.reverse_clock else 1)) % 360
        return station, direction

    def detector(self, station, clock):
        step = signed_angle(clock - self.centre_clock) / self.arc
        offset = (np.asarray(station) - self.station) / self.axial_span
        x = (offset * (-1 if self.reverse_axial else 1) + .5) * self.width - .5
        y = (step * (-1 if self.reverse_clock else 1) + .5) * self.height - .5
        return x, y

    def summary(self):
        return {
            "start_mm": rounded(self.start, 4),
            "end_mm": rounded(self.end, 4),
            "centre_clock": clock_label(self.centre_clock),
            "centre_degrees": self.centre_clock,
            "arc_degrees": self.arc,
            "axial_mm_per_px": rounded(self.axial_mm_per_px, 6),
            "circumferential_mm_per_px": rounded(self.arc_mm_per_px, 6),
            "cell_mm2": rounded(self.pixel_area, 8),
        }

    def position(self, x, y):
        station, angle = self.physical(x, y)
        return {
            "station_mm": rounded(station, 5),
            "clock_deg": rounded(angle, 5),
            "clock": clock_label(angle),
            "source_x": rounded(x, 5),
            "source_y": rounded(y, 5),
        }

    def physical_distance(self, a, b):
        return float(np.hypot(
            (float(a[0]) - float(b[0])) * self.axial_mm_per_px,
            (float(a[1]) - float(b[1])) * self.arc_mm_per_px,
        ))


@dataclass(frozen=True)
class Window:
    start: float
    end: float
    begin_angle: float
    sweep: float
    width: int
    height: int

    @classmethod
    def parse(cls, fields, pipe, *, defaults):
        data = mapping(fields, "Wall window")
        start = value_range(data.get("start_mm", defaults[0]), "First station", 0, pipe["length_mm"])
        end = value_range(data.get("end_mm", defaults[1]), "Last station", 0, pipe["length_mm"])
        if end - start < 1:
            raise InputError("The end station must be at least 1 mm past the first.")
        angle = value_range(data.get("begin_deg", defaults[2]), "Starting clock degrees", 0, 360) % 360
        sweep = value_range(data.get("sweep_deg", defaults[3]), "Clockwise sweep", 2, 360)
        axial_pitch = value_range(data.get("pitch_mm", 1), "Station sample pitch (mm)", .2, 300)
        angular_pitch = value_range(data.get("pitch_deg", 2), "Clock sample pitch (degrees)", .25, 20)
        width = int(np.ceil((end - start) / axial_pitch))
        height = int(np.ceil(sweep / angular_pitch))
        if width > 1400 or height > 900 or width * height > GRID_LIMIT:
            raise InputError("Use a smaller wall window or a coarser sample pitch.")
        return cls(start, end, angle, sweep, width, height)

    @property
    def pitch_mm(self):
        return (self.end - self.start) / self.width

    @property
    def pitch_deg(self):
        return self.sweep / self.height

    def coordinates(self):
        station = self.start + (np.arange(self.width) + .5) * self.pitch_mm
        angle = (self.begin_angle + (np.arange(self.height) + .5) * self.pitch_deg) % 360
        return np.meshgrid(station, angle)

    def position(self, x, y):
        return self.start + (x + .5) * self.pitch_mm, (self.begin_angle + (y + .5) * self.pitch_deg) % 360

    def area(self, diameter):
        return pi * diameter * self.pitch_mm * self.pitch_deg / 360

    def summary(self):
        return {
            "start_mm": self.start, "end_mm": self.end, "begin_deg": self.begin_angle, "sweep_deg": self.sweep,
            "columns": self.width, "rows": self.height, "pitch_mm": self.pitch_mm, "pitch_deg": self.pitch_deg,
        }


def sample_grid(image, valid, x, y, *, wrap=False):
    height, width = valid.shape
    valid_geometry = (x >= 0) & (x <= width - 1)
    if wrap:
        y = (y + 1) % height
        y += 1
        valid = np.pad(valid, ((2, 2), (0, 0)), mode="wrap")
        additions = ((2, 2), (0, 0), (0, 0)) if image.ndim == 3 else ((2, 2), (0, 0))
        image = np.pad(image, additions, mode="wrap")
    else:
        valid_geometry &= (y >= 0) & (y <= height - 1)
    coords = np.stack((y, x))
    weight = map_coordinates(valid.astype(float), coords, order=1, mode="constant", cval=0)
    support = (weight >= 1 - 1e-7) & valid_geometry
    if image.ndim == 3:
        values = np.stack([
            map_coordinates(image[:, :, ch].astype(float), coords, order=1, mode="constant", cval=0)
            for ch in range(image.shape[2])
        ], axis=-1)
    else:
        values = map_coordinates(image.astype(float), coords, order=1, mode="constant", cval=0)
    return values, support


def project_wall(detector, place, station, clockwise):
    x, y = place.detector(station, clockwise)
    rgb, present = sample_grid(detector.rgb, detector.valid, x, y, wrap=place.arc == 360)
    return rgb, present, x, y
