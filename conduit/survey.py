"""Pipe, inspection runs, calibrated footage, and immutable source metadata."""

from dataclasses import asdict, dataclass
from pathlib import PurePath

from .imaging.values import InputError, boolean, instant, integer, mapping, member, now_iso, text_value, value_range

MAX_CAPTURES = 48
MAX_RUNS = 12
MAX_SURVEYS = 32
CAPTURE_ROLES = ("wall", "reference", "detail")
RUN_DIRECTIONS = ("with-station", "against-station", "stationary")


@dataclass(frozen=True)
class Pipe:
    title: str
    asset_code: str
    length_mm: float
    diameter_mm: float
    datum: str
    operator: str
    notes: str
    synthetic: bool

    @classmethod
    def parse(cls, obj, *, synthetic=False):
        fields = mapping(obj, "Pipe")
        return cls(
            title=text_value(fields.get("title", ""), "Survey name", 92),
            asset_code=text_value(fields.get("asset_code", ""), "Pipe identifier", 64),
            length_mm=value_range(fields.get("length_mm"), "Pipe length (mm)", 100, 100000000),
            diameter_mm=value_range(fields.get("diameter_mm"), "Inner diameter (mm)", 8, 16000),
            datum=text_value(fields.get("datum", ""), "Station datum", 180),
            operator=text_value(fields.get("operator", ""), "Inspector", 90, required=False),
            notes=text_value(fields.get("notes", ""), "Survey notes", 1800, required=False),
            synthetic=synthetic,
        )

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class Run:
    title: str
    direction: str
    started_at: str
    access: str
    note: str

    @classmethod
    def parse(cls, obj):
        fields = mapping(obj, "Inspection run")
        return cls(
            title=text_value(fields.get("title", ""), "Run name", 84),
            direction=member(fields.get("direction", "with-station"), RUN_DIRECTIONS, "Inspection direction"),
            started_at=instant(fields.get("started_at") or now_iso(), "Run start").isoformat(timespec="seconds"),
            access=text_value(fields.get("access", ""), "Access point", 140, required=False),
            note=text_value(fields.get("note", ""), "Run note", 1000, required=False),
        )

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class Capture:
    title: str
    captured_at: str
    station_mm: float
    axial_span_mm: float
    clock_deg: float
    arc_deg: float
    reverse_axial: bool
    reverse_clock: bool
    role: str
    lighting: str
    note: str
    synthetic: bool

    @classmethod
    def parse(cls, obj, pipe, *, synthetic=False):
        fields = mapping(obj, "Capture geometry")
        station = value_range(fields.get("station_mm"), "Centre station (mm)", 0, pipe.length_mm)
        span = value_range(fields.get("axial_span_mm"), "Axial field width (mm)", 2, pipe.length_mm)
        if station - span * .5 < -1e-6 or station + span * .5 > pipe.length_mm + 1e-6:
            raise InputError("The capture extends outside the declared pipe stations.")
        return cls(
            title=text_value(fields.get("title", ""), "Capture name", 96),
            captured_at=instant(fields.get("captured_at") or now_iso()).isoformat(timespec="seconds"),
            station_mm=station,
            axial_span_mm=span,
            clock_deg=value_range(fields.get("clock_deg"), "Centre clock position (degrees)", 0, 360) % 360,
            arc_deg=value_range(fields.get("arc_deg"), "Visible arc (degrees)", 2, 360),
            reverse_axial=boolean(fields.get("reverse_axial", False), "Reverse axial"),
            reverse_clock=boolean(fields.get("reverse_clock", False), "Reverse clock"),
            role=member(fields.get("role", "wall"), CAPTURE_ROLES, "Capture role"),
            lighting=text_value(fields.get("lighting", ""), "Lighting label", 64, required=False),
            note=text_value(fields.get("note", ""), "Capture note", 1100, required=False),
            synthetic=synthetic,
        )

    def as_dict(self):
        return asdict(self)

    @property
    def start_mm(self):
        return self.station_mm - self.axial_span_mm * .5

    @property
    def end_mm(self):
        return self.station_mm + self.axial_span_mm * .5


def asset_name(value, fallback):
    raw = text_value(value or fallback, "File name", 160)
    name = PurePath(raw.replace("\\", "/")).name
    if name in ("", ".", ".."):
        raise InputError("Enter a usable file name.")
    return name


def expected_revision(obj):
    fields = mapping(obj, "Revisioned request")
    return integer(fields.get("revision"), "Survey revision", 0, 1000000)


@dataclass(frozen=True)
class Marker:
    title: str
    category: str
    x: float
    y: float
    note: str

    @classmethod
    def parse(cls, obj, shape):
        fields = mapping(obj, "Source marker")
        height, width = shape
        return cls(
            title=text_value(fields.get("title", ""), "Marker label", 78),
            category=member(
                fields.get("category", "observation"),
                ("observation", "joint", "scale", "surface", "anchor"),
                "Marker category",
            ),
            x=value_range(fields.get("x"), "Marker column", 0, width - 1),
            y=value_range(fields.get("y"), "Marker row", 0, height - 1),
            note=text_value(fields.get("note", ""), "Marker note", 450, required=False),
        )

    def as_dict(self):
        return asdict(self)
