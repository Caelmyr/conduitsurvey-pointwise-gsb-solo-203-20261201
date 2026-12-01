"""Page-visible analysis tools and common preview/record requests."""

from dataclasses import dataclass

import numpy as np

from . import acquisition, calibration, cells, measure, trace_compare, wallmap
from .imaging import colour, contours, optical_quality, quality, registration, texture
from .imaging.render import histogram_review, result_image
from .imaging.values import InputError, mapping, record_id, sequence
from .result import Reading, source_coordinates


@dataclass(frozen=True)
class Tool:
    key: str
    title: str
    category: str
    source: str
    input_kind: str
    options: tuple
    function: object

    def public(self):
        return {
            "key": self.key, "title": self.title, "category": self.category,
            "source": self.source, "input": self.input_kind,
            "options": [{"key": key, "label": label, "default": default} for key, label, default in self.options],
        }


def local_option(key, label, default):
    return key, label, default


O = local_option


def physicalize_period(src, payload):
    peaks = payload["peaks"]
    for row in peaks:
        row.pop("period_m", None)
        theta = np.radians(row["direction_degrees"]) - np.pi / 2
        k = row["cycles_per_pixel"] * np.array([np.cos(theta), np.sin(theta)])
        physical = k / [src.placement.axial_mm_per_px, src.placement.arc_mm_per_px]
        frequency = float(np.linalg.norm(physical))
        row["wall_period_mm"] = round(1 / frequency, 5) if frequency > 1e-10 else None
    payload["statistics"].pop("dominant_period_m", None)
    payload["statistics"]["dominant_period_mm"] = peaks[0]["wall_period_mm"] if peaks else None
    payload["legend"] = "Spatial frequency is measured on measured native pixels and converted using separate axial and wall-arc scales."


def contour_lengths(src, payload):
    # Full coordinates are used for physical length inside the contour kernel.
    payload["legend"] = "Supported luminance paths stop at missing source. Coordinates and lengths use the calibrated wall plane."
    payload["statistics"]["luminance_levels"] = payload["statistics"].pop("levelount")


def edge_units(src, payload):
    stats = payload["statistics"]
    vector = np.diff(np.asarray(payload["markers"], dtype=float), axis=0)[0]
    normal = np.array([-vector[1], vector[0]]) / np.linalg.norm(vector)
    scale = np.linalg.norm(normal * [src.placement.axial_mm_per_px, src.placement.arc_mm_per_px])
    if stats["edge_width_px"] is not None:
        stats["edge_width_mm"] = round(stats["edge_width_px"] * scale, 6)
    if stats["mtf50_cycles_per_px"] is not None:
        stats["mtf50_cycles_per_mm"] = round(stats["mtf50_cycles_per_px"] / scale, 6)


def adapt_generic(ctx, computing, rows_key, *, palette="lagoon", overlay=None, post=None, pair=False):
    src = ctx.source
    if pair:
        first, second = wallmap.pair_groups(ctx)
        payload, arrays = computing(first.detector, second.detector, ctx.args)
    else:
        payload, arrays = computing(src.detector, ctx.args)
    if post:
        post(src, payload)
    rows = payload.get(rows_key, []) if rows_key else []
    if rows and not isinstance(rows[0], dict):
        raise RuntimeError("Expected a named source reading table.")
    options = {"palette": payload.get("palette", palette)}
    pixels, span = result_image(arrays, options, overlay)
    extra = {k: v for k, v in payload.items() if k not in ("title", "statistics", "legend", rows_key)}
    extra["display_range"] = span.payload()
    if pair:
        coordinates = source_coordinates(src)
        coordinates["mapped_second"] = second.id
        coordinates["second_to_first"] = payload["matrix"]
    else:
        coordinates = source_coordinates(src)
    return Reading(
        payload["title"], payload.get("legend", "Measured output with the original source support."),
        payload["statistics"], rows, tuple(rows[0]) if rows else (), pixels, arrays, coordinates, extra,
    )


def wall_luminance(ctx):
    return adapt_generic(ctx, histogram_review, "distribution", overlay="warm")


def wall_patch(ctx):
    return adapt_generic(ctx, colour.patch_colour, "channels", overlay="unusual")


def neutral_panel(ctx):
    return adapt_generic(ctx, colour.neutral_balance, "gains", overlay="clipping")


def illumination(ctx):
    return adapt_generic(ctx, colour.exposure_falloff, "quadrants", overlay="shade")


def uniform_patch(ctx):
    return adapt_generic(ctx, quality.flatness_grid, "cells", palette="icefire", overlay="uncertain")


def focus_field(ctx):
    return adapt_generic(ctx, quality.focus_grid, "windows", overlay="uncertain")


def roughness(ctx):
    return adapt_generic(ctx, texture.surface_roughness, None)


def ripple_direction(ctx):
    return adapt_generic(ctx, texture.surface_direction, "angular_bands", overlay="ripple")


def periodic_texture(ctx):
    return adapt_generic(ctx, texture.ripple_spectrum, "peaks", overlay="selection", post=physicalize_period)


def edge_field(ctx):
    return adapt_generic(ctx, texture.edge_density, None, overlay="edge")


def luminance_contours(ctx):
    return adapt_generic(ctx, contours.draw_contours, "paths", overlay="path", post=contour_lengths)


def edge_reference(ctx):
    return adapt_generic(ctx, optical_quality.inspect_edge, "modulation", overlay="selection", post=edge_units)


def camera_alignment(ctx):
    return adapt_generic(ctx, registration.registration_report, "fit_markers", pair=True)


def aligned_luminance(ctx):
    return adapt_generic(ctx, registration.paired_light, "fit_markers", palette="icefire", overlay="warm", pair=True)


def check_overlay(ctx):
    return adapt_generic(ctx, registration.overlay_payload, "fit_markers", pair=True)


WALL_OPTIONS = (
    O("window.start_mm", "First station · mm", None),
    O("window.end_mm", "Last station · mm", None),
    O("window.begin_deg", "Clock start · °", 0),
    O("window.sweep_deg", "Clock sweep · °", 360),
    O("window.pitch_mm", "Station step · mm", None),
    O("window.pitch_deg", "Clock step · °", 2),
)
ALIGN_OPTIONS = (
    O("shift_x", "Move second photo horizontally · px", 0),
    O("shift_y", "Move second photo vertically · px", 0),
    O("marker_tolerance_px", "Marker tolerance · px", 2),
)
CELL_BAND_OPTIONS = (
    O("band_start_mm", "Band first station · mm", 200),
    O("band_end_mm", "Band last station · mm", 216),
    O("band_begin_deg", "Band beginning clock · °", 358),
    O("band_sweep_deg", "Band clockwise sweep · °", 4),
    O("cell_width_mm", "Cell axial width · mm", 4),
    O("cell_angle_deg", "Cell clock width · °", 4),
    O("dark_threshold", "Linear dark threshold", .30),
)
CATALOG = {}
for tool in (
    Tool("acquisition-ledger", "Run acquisition ledger", "Pipe wall", "run", "wall",
         (*WALL_OPTIONS, O("minimum_arc_fraction", "Required fraction of arc", .35)), acquisition.sequence_review),
    Tool("scale-witness", "Physical scale witness", "Source measurements", "single", "scale-spans",
         (O("minimum_visible", "Required visible fraction", .95), O("residual_mm", "Witness tolerance · mm", .75)),
         calibration.compare_scale),
    Tool("wall-dimensions", "Wall and chord dimensions", "Source measurements", "single", "dimension-points", (),
         calibration.measured_distances),
    Tool("native-crop", "Native crop", "Source measurements", "single", "crop",
         (O("left", "Left column", None), O("top", "Top row", None),
          O("right", "Right column", None), O("bottom", "Bottom row", None)), calibration.calibration_crop),
    Tool("repeat-light-check", "Repeat light comparability", "Repeat inspection", "pair", "wall",
         (*WALL_OPTIONS, O("matching_fraction", "Required paired arc fraction", .60),
          O("maximum_spread", "Maximum light MAD", .12)), acquisition.optical_handoff),
    Tool("repeat-footprints", "Repeat change footprints", "Repeat inspection", "pair", "wall",
         (*WALL_OPTIONS, O("channel_change_codes", "Minimum code change", 18),
          O("minimum_component_cells", "Smallest changed footprint", 4)), acquisition.repeat_extent),
    Tool("cell-grid-builder", "Adopted wall cell grid", "Pipe wall", "multi", "wall",
         CELL_BAND_OPTIONS, cells.builder_reading),
    Tool("repeat-cell-darkening", "Repeat cell darkening", "Repeat inspection", "multi", "wall",
         CELL_BAND_OPTIONS, cells.darkening_dispatch),
    Tool("wall-coverage", "Wall coverage", "Pipe wall", "run", "wall", WALL_OPTIONS, wallmap.wall_coverage),
    Tool("support-spans", "Longitudinal support", "Pipe wall", "run", "wall",
         (*WALL_OPTIONS, O("minimum_arc_fraction", "Required fraction of arc", .5)), wallmap.support_spans),
    Tool("clock-section", "Clock on one station", "Pipe wall", "run", "wall",
         (*WALL_OPTIONS, O("station_mm", "Section station · mm", None)), wallmap.clock_section),
    Tool("repeat-transect", "Repeat wall transect", "Repeat inspection", "pair", "trace",
         (O("sample_pitch_mm", "Sample pitch · mm", None),), trace_compare.compare_trace),
    Tool("repeat-support", "Repeat support", "Repeat inspection", "pair", "wall",
         WALL_OPTIONS, wallmap.replay_neighbourhood),
    Tool("repeat-colour", "Repeat wall colour", "Repeat inspection", "pair", "wall",
         (*WALL_OPTIONS, O("delta_e", "Colour difference threshold", 5)), wallmap.colour_comparison),
    Tool("registration", "Camera registration", "Repeat inspection", "pair", "markers", ALIGN_OPTIONS, camera_alignment),
    Tool("camera-overlay", "Registered layer overlay", "Repeat inspection", "pair", "markers",
         (*ALIGN_OPTIONS, O("weight", "Second layer opacity", .5)), check_overlay),
    Tool("paired-luminance", "Registered light difference", "Repeat inspection", "pair", "markers-polygon",
         (*ALIGN_OPTIONS, O("delta_light", "Linear light threshold", .12)), aligned_luminance),
    Tool("surface-region", "Measured region", "Source measurements", "single", "polygon", (), measure.region_read),
    Tool("transect", "Surface transect", "Source measurements", "single", "trace",
         (O("sample_pitch_mm", "Sample pitch · mm", None),), measure.transect),
    Tool("joint-rows", "Joint cross-sections", "Source measurements", "single", "polygon",
         (O("joint_column", "Expected column · px", None), O("half_width_px", "Search radius · px", 42),
          O("minimum_notch", "Minimum light drop", .029), O("row_step", "Row interval · px", 5)), measure.joint_read),
    Tool("source-marks", "Named source markers", "Source measurements", "single", "none", (), measure.source_marker_table),
    Tool("surface-marks", "Local surface mark candidates", "Surface examination", "single", "polygon",
         (O("light_threshold", "Local darkness threshold", .11), O("minimum_pixels", "Smallest component · px", 7)),
         measure.surface_components),
    Tool("reflection", "Reflection footprint", "Surface examination", "single", "polygon",
         (O("light_threshold", "Reflection light threshold", .77), O("minimum_pixels", "Smallest component · px", 7),
          O("color_limit", "Maximum channel difference", .12)), measure.reflection),
    Tool("luminance-contours", "Luminance contours", "Surface examination", "single", "polygon",
         (O("smoothing", "Smoothing radius · px", .85), O("minimum_length", "Minimum open length · px", 8)), luminance_contours),
    Tool("contrast-edges", "Edge density", "Surface examination", "single", "polygon",
         (O("threshold", "Minimum edge strength", .07), O("radius", "Neighbourhood radius · px", 2.5)), edge_field),
    Tool("surface-direction", "Texture direction", "Surface examination", "single", "polygon", (), ripple_direction),
    Tool("periodic-texture", "Texture period", "Surface examination", "single", "polygon",
         (O("minimum_cycle_pixels", "Shortest period · px", 4), O("maximum_cycle_pixels", "Longest period · px", 50)), periodic_texture),
    Tool("surface-roughness", "Relative roughness", "Surface examination", "single", "polygon", (), roughness),
    Tool("focus", "Optical focus", "Image quality", "single", "polygon", (), focus_field),
    Tool("neutral", "Neutral reference", "Image quality", "single", "polygon", (), neutral_panel),
    Tool("light-histogram", "Luminance distribution", "Image quality", "single", "none", (), wall_luminance),
    Tool("light-falloff", "Light falloff", "Image quality", "single", "polygon",
         (O("radius", "Illumination averaging radius · px", 12), O("limit", "Allowable relative falloff", .18)), illumination),
    Tool("flat-target", "Flat target consistency", "Image quality", "single", "polygon", (), uniform_patch),
    Tool("colour-patch", "Colour patch", "Image quality", "single", "polygon", (), wall_patch),
    Tool("edge-reference", "Optical edge resolution", "Image quality", "single", "reference-edge", (), edge_reference),
):
    CATALOG[tool.key] = tool


def tools():
    return [tool.public() for tool in CATALOG.values()]


def lookup(code):
    if not isinstance(code, str) or code not in CATALOG:
        raise InputError("Choose an available inspection operation.")
    return CATALOG[code]


def request_data(raw):
    body = mapping(raw, "Measurement request")
    tool = lookup(body.get("operation"))
    captures = [record_id(x, "capture") for x in sequence(body.get("capture_ids", []), "Source photographs", 0, 6)]
    if len(set(captures)) != len(captures):
        raise InputError("Choose distinct source photographs.")
    if tool.source == "single" and len(captures) != 1:
        raise InputError(f"{tool.title} needs one source photograph.")
    if tool.source == "pair" and len(captures) != 2:
        raise InputError(f"{tool.title} needs two source photographs.")
    if tool.source == "multi" and not 2 <= len(captures) <= 6:
        raise InputError(f"{tool.title} needs the old witness photographs and the new calibrated photograph.")
    if tool.source == "run" and len(captures) > 1:
        raise InputError("Choose one source photograph or a complete run.")
    run = body.get("run_id")
    if run:
        record_id(run, "run")
    if tool.source == "run" and not run and not captures:
        raise InputError("Choose a run for this wall reading.")
    return tool, captures, run, dict(mapping(body.get("args", {}), "Measurement options"))
