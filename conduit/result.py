"""Uniform result contract for transient previews and immutable readings."""

from dataclasses import dataclass, field
from math import isfinite

import numpy as np

from .imaging.values import InputError


@dataclass
class Reading:
    title: str
    explanation: str
    summary: dict
    rows: list = field(default_factory=list)
    columns: tuple = ()
    drawing: np.ndarray | None = None
    layers: dict = field(default_factory=dict)
    coordinates: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.drawing is not None:
            image = np.asarray(self.drawing)
            if image.ndim != 3 or image.shape[2] not in (3, 4) or image.dtype != np.uint8:
                raise RuntimeError("Result drawing must be an RGB or RGBA byte raster.")
        for name, value in self.layers.items():
            if not isinstance(value, np.ndarray) or value.ndim not in (2, 3):
                raise RuntimeError(f"Result layer {name} must be a numeric raster.")

    def public(self, *, table_limit=128):
        return to_json({
            "title": self.title,
            "explanation": self.explanation,
            "summary": self.summary,
            "columns": list(self.columns),
            "rows": self.rows[:table_limit],
            "row_count": len(self.rows),
            "coordinates": self.coordinates,
            "extra": self.extra,
        })


def to_json(value):
    if isinstance(value, (np.bool_, np.integer)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if isfinite(value) else None
    if isinstance(value, np.ndarray):
        return to_json(value.tolist())
    if isinstance(value, dict):
        return {str(key): to_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(item) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    raise TypeError(f"Cannot represent {type(value).__name__} in a reading.")


@dataclass(frozen=True)
class Source:
    item: dict
    detector: object
    placement: object

    @property
    def id(self):
        return self.item["id"]

    @property
    def name(self):
        return self.item["geometry"]["title"]

    def receipt(self):
        return {
            "id": self.id,
            "title": self.name,
            "geometry": self.item["geometry"],
            "source": self.item["source"],
            "run_id": self.item["run_id"],
            "placement": self.placement.summary(),
        }


@dataclass
class Workspace:
    pipe: dict
    sources: list
    runs: list
    args: dict
    loader: object = None

    @property
    def source(self):
        if not self.sources:
            raise InputError("Choose a source photograph.")
        return self.sources[0]

    @property
    def pair(self):
        if len(self.sources) != 2:
            raise InputError("Choose two distinct source photographs.")
        return self.sources


def source_coordinates(src):
    return {
        "kind": "source",
        "capture_id": src.id,
        "width": src.placement.width,
        "height": src.placement.height,
        "geometry": src.placement.summary(),
    }


def field_coordinates(window, capture_refs):
    def row(src):
        return {"id": src.id, "title": src.name, "run_id": src.item["run_id"]}
    return {
        "kind": "pipe-wall",
        "window": window.summary(),
        "shape": [window.height, window.width],
        "source_index": [row(s) for s in capture_refs],
    }
