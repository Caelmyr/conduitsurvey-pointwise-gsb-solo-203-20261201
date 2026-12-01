"""Deterministic cell-registry training survey.

Two calibrated 64x32 historical photographs split the band at a detector column
boundary, and one new calibrated photograph of the same segment contains
controlled newly dark, already dark, brightened and missing positions. All
images and independent support masks are generated in-process.
"""

from io import BytesIO

import numpy as np
from PIL import Image

from .intake import prepare_import
from .survey import Capture, Pipe, Run

CELL_DEMO_LABEL = "training-pipe-cell-darkening-v1"

WIDTH, HEIGHT = 64, 32
STATION_CENTRE = 216.0
AXIAL_SPAN = 32.0
CLOCK_CENTRE = 0.0
ARC = 16.0
LEFT_COLUMNS = (4, 17)      # original detector columns 4..16 inclusive (column 16 overlaps the right photo)
RIGHT_COLUMNS = (16, 28)    # original detector columns 16..27 inclusive; column 16 is the shared seam

BASE_RGB = (178, 182, 176)   # linear luminance comfortably above 0.30 (~0.45)
DARK_RGB = (52, 54, 50)      # linear luminance below 0.30 (~0.034)
BRIGHT_RGB = (232, 234, 228) # linear luminance ~0.81


def _png(array):
    stream = BytesIO()
    Image.fromarray(array).save(stream, format="PNG", compress_level=5)
    return stream.getvalue()


def _station_clock_grid():
    position = (np.arange(WIDTH, dtype=float) + .5) / WIDTH - .5
    angles = (np.arange(HEIGHT, dtype=float) + .5) / HEIGHT - .5
    station, clock = np.meshgrid(
        STATION_CENTRE + position * AXIAL_SPAN,
        CLOCK_CENTRE + angles * ARC,
    )
    # Unwrap clock onto the continuous 358..362 axis for patch tests.
    clock = 358 + np.mod(clock - 358, 360)
    return station, clock


def _frame(base, column_span, gaps):
    image = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
    image[:, :, :3] = base
    alpha = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    independent = np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)
    c0, c1 = column_span
    alpha[:, c0:c1] = 255
    for c0p, c1p, r0p, r1p in gaps:
        independent[r0p:r1p, c0p:c1p] = 0
    image[:, :, 3] = alpha
    return _png(image), _png(independent)


def _old_photographs():
    station, clock = _station_clock_grid()
    left = np.tile(np.array(BASE_RGB, dtype=np.uint8), (HEIGHT, WIDTH, 1))
    right = left.copy()
    # A patch already dark in the historical union (station ~204, clock ~359).
    already = (station >= 203.4) & (station <= 204.7) & (clock >= 358.9) & (clock <= 359.9)
    left[already] = DARK_RGB
    # A dark patch inside the right old image that the new photo keeps dark - still "already dark".
    old_right_dark = (station >= 210.2) & (station <= 211.0) & (clock >= 360.3) & (clock <= 361.2)
    right[old_right_dark] = DARK_RGB
    # Bright/dark conflict on the shared seam (detector column 16, station 208.0-208.5): the left
    # historical photo stays bright while the right one is dark. Held for judgement, upper bound only.
    conflict = (station >= 208.0) & (station < 208.5) & (clock >= 358.4) & (clock <= 359.4)
    right[conflict] = DARK_RGB
    left_png, left_mask = _frame(left, LEFT_COLUMNS, [])
    right_png, right_mask = _frame(right, RIGHT_COLUMNS, [])
    return (left_png, left_mask), (right_png, right_mask), (already | old_right_dark)


def _new_photograph(old_dark):
    station, clock = _station_clock_grid()
    image = np.tile(np.array(BASE_RGB, dtype=np.uint8), (HEIGHT, WIDTH, 1))
    independent = np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)

    # Newly dark region inside the 206-210 cell, spanning more than one eighth of a 4mm x 4deg cell.
    new_dark = (station >= 207.0) & (station <= 209.0) & (clock >= 359.0) & (clock <= 361.0)
    # A brightened old-dark patch (excluded; old already dark anyway).
    brightened = (station >= 203.4) & (station <= 204.7) & (clock >= 358.9) & (clock <= 359.9)
    # A small newly dark smudge near the 210 boundary, smaller than one eighth of a cell.
    smudge = (station >= 210.05) & (station <= 210.55) & (clock >= 359.6) & (clock <= 360.1)
    # A position the new photo does not measure (independent support gap), old bright there.
    # It covers well over one eighth of the adopted R1C3 cell, so the cell is an evidence gap:
    # the confirmed lower bound stays zero while the possible upper bound exceeds one eighth.
    missing = (station >= 211.2) & (station <= 213.6) & (clock >= 358.4) & (clock <= 361.6)

    image[new_dark | smudge] = DARK_RGB
    image[brightened] = BRIGHT_RGB
    independent[missing] = 0
    rgba = np.dstack((image, np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)))
    return _png(rgba), _png(independent), {
        "new_dark": new_dark, "brightened": brightened, "smudge": smudge, "missing": missing,
    }


def built_in_cell_demo():
    pipe = Pipe.parse({
        "title": "Cedar 12 cell darkening trainer",
        "asset_code": "CS-12-CELL",
        "length_mm": 400,
        "diameter_mm": 100,
        "datum": "Inlet collar face",
        "operator": "Training bench",
        "notes": "Synthetic 64x32 pair covering 200-216 mm across 358-2 degrees, plus a calibrated repeat.",
    }, synthetic=True)
    (left_png, left_mask), (right_png, right_mask), _ = _old_photographs()
    new_png, new_mask, _ = _new_photograph(None)

    baseline = Run.parse({
        "title": "Baseline pass · historical pair",
        "direction": "with-station",
        "started_at": "2026-11-28T09:10:00Z",
        "access": "Inlet collar",
        "note": "Two historical 64x32 photographs with complementary independent support masks.",
    })
    repeat = Run.parse({
        "title": "Repeat pass · calibrated new original",
        "direction": "with-station",
        "started_at": "2026-12-01T09:12:00Z",
        "access": "Inlet collar",
        "note": "New calibrated original with controlled darkening, a brightened patch and a support gap.",
    })

    common = {
        "station_mm": STATION_CENTRE, "axial_span_mm": AXIAL_SPAN,
        "clock_deg": CLOCK_CENTRE, "arc_deg": ARC, "role": "wall",
    }
    left_capture = Capture.parse({
        **common, "title": "Old left · columns 4-15", "captured_at": "2026-11-28T09:10:10Z",
        "lighting": "bench lamp", "note": "Sees original detector columns 4 through 15 inclusive.",
    }, pipe, synthetic=True)
    right_capture = Capture.parse({
        **common, "title": "Old right · columns 16-27", "captured_at": "2026-11-28T09:11:20Z",
        "lighting": "bench lamp", "note": "Sees original detector columns 16 through 27 inclusive.",
    }, pipe, synthetic=True)
    new_capture = Capture.parse({
        **common, "title": "New calibrated repeat", "captured_at": "2026-12-01T09:12:30Z",
        "lighting": "return lamp", "note": "Same segment; independent mask hides one old-bright region.",
    }, pipe, synthetic=True)

    prepared = [
        (baseline, [
            (left_capture, prepare_import(left_png, "old-left.png", left_mask, "old-left-support.png")),
            (right_capture, prepare_import(right_png, "old-right.png", right_mask, "old-right-support.png")),
        ]),
        (repeat, [
            (new_capture, prepare_import(new_png, "new-repeat.png", new_mask, "new-repeat-support.png")),
        ]),
    ]
    return pipe, prepared
