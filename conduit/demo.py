"""Deterministic training captures of a pipe wall with explicit supported pixels."""

from io import BytesIO

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from .geometry import signed_angle
from .intake import prepare_import
from .survey import Capture, Pipe, Run


DEMO_LABEL = "training-pipe-cedar-12-v1"
DEFAULT_CAPTURE = {"width": 720, "height": 312}


def _png(array):
    file = BytesIO()
    Image.fromarray(array).save(file, format="PNG", compress_level=5)
    return file.getvalue()


def _texture(seed, shape):
    generator = np.random.default_rng(seed)
    return (
        gaussian_filter(generator.standard_normal(shape), 7) * 55
        + gaussian_filter(generator.standard_normal(shape), 2) * 19
        + generator.normal(0, 1.55, shape)
    )


def draw_wall(capture, config):
    height, width = config.get("height", DEFAULT_CAPTURE["height"]), config.get("width", DEFAULT_CAPTURE["width"])
    position = (np.arange(width, dtype=float) + .5) / width - .5
    angles = (np.arange(height, dtype=float) + .5) / height - .5
    if capture.reverse_axial:
        position *= -1
    if capture.reverse_clock:
        angles *= -1
    station, clock = np.meshgrid(
        capture.station_mm + position * capture.axial_span_mm,
        capture.clock_deg + angles * capture.arc_deg,
    )
    theta = np.deg2rad(clock)
    texture = _texture(config["seed"], station.shape)
    light_source = 0 if config.get("after", False) else .15
    core = .45 + .55 * np.exp(-.8 * (np.linspace(-1, 1, height)[:, None] - light_source) ** 2)
    warm = 9 * np.cos(theta - .6) + 5 * np.sin(theta + station / 260)
    ripples = 4.5 * np.sin(station * .31 + np.cos(theta * 6) * 1.6)
    ribs = 3.6 * np.sin(station * .065 - theta * 3.5 + .5)
    source_light = 110 * core + 17 + warm + texture + ripples + ribs
    close_ring = 618.0 + 1.8 * np.sin(theta * 3.0 + .2)
    second_edge = 633.0 + .8 * np.sin(theta * 2.0)
    close_ring += config.get("shift_mm", 0.0)
    narrow = station - close_ring
    second = station - second_edge
    # The first notch follows the actual mock joint. The second belongs to a sleeve shoulder.
    primary_ink = (43 + 18 * np.cos(theta + .62)) * np.exp(-.5 * (narrow / 1.6) ** 2)
    secondary_ink = (38 + 26 * np.sin(theta * 2 + .4)) * np.exp(-.5 * (second / 2.1) ** 2)
    raised_rims = 15 * np.exp(-.5 * ((narrow - 4.8) / 2.3) ** 2) + 9 * np.exp(-.5 * ((second - 5.7) / 3.4) ** 2)
    stain_x = ((station - (743 if config.get("after", False) else 724)) / 58)
    stain_theta = signed_angle(clock - 101) / 25
    stains = np.clip(1 - stain_x ** 2 - stain_theta ** 2, 0, 1) ** .6
    chip = np.exp(-((station - 514 - 7 * np.sin(theta * 2)) / 8) ** 2
                  - (signed_angle(clock + 22) / 11) ** 2)
    highlight = 128 * np.exp(-((station - 681) / 24) ** 2
                             - (signed_angle(clock - (18 if config.get("after") else 29)) / 8) ** 2)
    oxide = 22 * stains + 5.0 * np.sin(theta + .7)
    density = source_light - primary_ink - secondary_ink + raised_rims - 45 * chip + highlight
    cool = 7.5 * np.sin(theta - .25)
    rgb = np.stack([
        density + 10 + oxide / 2.4,
        density + 4 - 9 * stains,
        density - 7 + cool - 17 * stains,
    ], axis=-1)
    if config.get("role") == "reference":
        rgb = flat_target(rgb, position, angles)
    image = np.rint(np.clip(rgb, 0, 255)).astype(np.uint8)
    alpha = np.full((height, width), 255, dtype=np.uint8)
    independent = np.full_like(alpha, 255)
    for gap in config.get("gaps", []):
        centre, angular, dx, dy, detector = gap
        hit = ((station - centre) / dx) ** 8 + (signed_angle(clock - angular) / dy) ** 8 <= 1
        if detector:
            alpha[hit] = 0
        else:
            independent[hit] = 0
    return _png(np.dstack((image, alpha))), _png(independent) if np.any(independent == 0) else None


def flat_target(rgb, position, angles):
    plane = rgb.copy()
    size = (len(angles), len(position))
    pos, arc = np.meshgrid(position, angles)
    target = (np.abs(pos) <= .24) & (np.abs(arc) <= .32)
    patch = np.where(pos < .04 + .055 * arc, 75, 164).astype(float)
    patch += 2.5 * np.sin(pos * 90)
    plane[target] = np.broadcast_to(patch[..., None], (*size, 3))[target]
    for direction in (0, 1):
        if direction == 0:
            marker = (np.abs(pos + .10) <= .007) & (np.abs(arc) < .19)
        else:
            marker = (np.abs(pos + .10) <= .10) & (np.abs(arc + .11) <= .012)
        plane[marker] = (208, 192, 167)
    return plane


RUNS = (
    (
        {"title": "Pass A · intake to coupling", "direction": "with-station",
         "started_at": "2026-11-30T01:14:00Z", "access": "Inlet collar",
         "note": "Synthetic inspection under the first lamp setting."},
        (
            {"title": "A01 · inlet wall", "station_mm": 350, "axial_span_mm": 460, "clock_deg": 325,
             "arc_deg": 150, "seed": 10, "gaps": [(310, 10, 17, 21, False)]},
            {"title": "A02 · sleeve crown", "station_mm": 632, "axial_span_mm": 380, "clock_deg": 21,
             "arc_deg": 174, "seed": 16, "gaps": [(603, 12, 19, 12, True), (711, 58, 14, 12, False)]},
            {"title": "A03 · lower wall", "station_mm": 622, "axial_span_mm": 420, "clock_deg": 170,
             "arc_deg": 184, "seed": 29, "gaps": [(680, 147, 23, 23, True)]},
            {"title": "A04 · neutral edge", "station_mm": 820, "axial_span_mm": 120, "clock_deg": 202,
             "arc_deg": 62, "seed": 30, "role": "reference", "width": 480, "height": 240},
        ),
    ),
    (
        {"title": "Pass B · repeat after cleaning", "direction": "against-station",
         "started_at": "2026-11-30T01:47:00Z", "access": "Outlet flange",
         "note": "Synthetic return with a different lamp and an independently recorded support mask."},
        (
            {"title": "B01 · crown repeat", "station_mm": 634, "axial_span_mm": 382, "clock_deg": 25,
             "arc_deg": 174, "seed": 101, "shift_mm": 2.3, "after": True,
             "reverse_axial": True, "gaps": [(620, 44, 17, 21, False), (577, 9, 12, 8, True)]},
            {"title": "B02 · lower wall repeat", "station_mm": 618, "axial_span_mm": 420, "clock_deg": 163,
             "arc_deg": 184, "seed": 107, "shift_mm": 2.3, "after": True,
             "reverse_axial": True, "reverse_clock": True, "gaps": [(656, 197, 21, 14, True)]},
            {"title": "B03 · outlet wall", "station_mm": 1132, "axial_span_mm": 400, "clock_deg": 61,
             "arc_deg": 170, "seed": 119, "after": True,
             "reverse_axial": True, "gaps": [(1074, 79, 20, 22, False)]},
        ),
    ),
    (
        {"title": "Pass C · close repeat", "direction": "stationary",
         "started_at": "2026-11-30T02:16:00Z", "access": "Outlet flange",
         "note": "Third synthetic observation with greater magnification and a different missing patch."},
        (
            {"title": "C01 · joint detail", "station_mm": 621, "axial_span_mm": 164, "clock_deg": 34,
             "arc_deg": 105, "seed": 113, "shift_mm": 2.3, "after": True, "role": "detail",
             "gaps": [(621, 32, 10, 8, False)]},
        ),
    ),
)


def built_in():
    pipe = Pipe.parse({
        "title": "Cedar 12",
        "asset_code": "CS-12",
        "length_mm": 1750,
        "diameter_mm": 190,
        "datum": "Inlet collar face",
        "operator": "Training bench",
        "notes": "Three example runs on the same cylindrical plane. All source photos and masks are program-generated.",
    }, synthetic=True)
    ready = []
    for run_index, (run_inputs, configs) in enumerate(RUNS):
        run = Run.parse(run_inputs)
        scans = []
        for frame_index, config in enumerate(configs):
            capture = Capture.parse({
                **config,
                "captured_at": f"2026-11-30T0{1 if run_index < 2 else 2}:{14 + frame_index if run_index == 0 else 47 + frame_index if run_index == 1 else 16}:10Z",
                "lighting": "return lamp" if config.get("after") else "bench lamp",
                "note": "Program-generated source." + (" Contains intentional unobserved pixels." if config.get("gaps") else ""),
            }, pipe, synthetic=True)
            photo, mask = draw_wall(capture, config)
            label = capture.title[:3].lower()
            scans.append((capture, prepare_import(photo, label + "-wall.png", mask, label + "-visibility.png")))
        ready.append((run, scans))
    return pipe, ready
