#!/usr/bin/env python3
"""End-to-end demonstration of the three-photo repeat-point board.

Run from the repository root, pointing at an empty data directory:

    python3 scripts/demo_triple_board.py /tmp/triple-board-demo

The generated photographs are written into that directory; the survey database
is created beside them.  All inputs are program-generated training material.
"""

from io import BytesIO
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from conduit.intake import prepare_import  # noqa: E402
from conduit.service import Desk  # noqa: E402
from conduit.store import Library  # noqa: E402
from conduit.survey import Capture, Pipe, Run  # noqa: E402
from conduit.triple_board import WITNESS_RADIUS_MM  # noqa: E402

WIDTH, HEIGHT = 200, 120
AXIAL, ARC = 200.0, 120.0

AB_COLS = [(144, 144), (168, 168), (49, 41), (67, 59), (87, 79), (111, 103), (139, 131)]
AC_COLS = [(48, 48), (74, 74), (100, 100), (125, 125), (147, 139), (168, 160)]
BC_COLS = [(51, 51), (83, 83), (121, 121)]
ROWS = {"AB": (50, 10), "AC": (94, 14), "BC": (105, 65)}

DARK_SPOTS = {
    "A": [(x, ROWS["AB"][0]) for x, _ in AB_COLS] + [(x, ROWS["AC"][0]) for x, _ in AC_COLS],
    "B": [(x, ROWS["AB"][1]) for _, x in AB_COLS]
         + [(x, ROWS["BC"][0]) for x, _ in BC_COLS] + [(148, 10), (152, 10)],
    "C": [(x, ROWS["AC"][1]) for _, x in AC_COLS] + [(x, ROWS["BC"][1]) for _, x in BC_COLS],
}
CENTRE_CLOCK = {"A": 320.0, "B": 0.0, "C": 40.0}
STATIONS = {"A": 500.0, "B": 1000.0, "C": 1500.0}


def render_photo(key, out_dir):
    rng = np.random.default_rng({"A": 11, "B": 23, "C": 37}[key])
    rgb = np.clip(rng.normal(150, 14, (HEIGHT, WIDTH, 3)), 0, 255).astype(np.uint8)
    alpha = np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)
    mask = np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)
    for x, y in DARK_SPOTS[key]:
        rgb[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = (16, 14, 12)
    if key == "B":
        # Independent mask gap near the second witness aperture.
        mask[2:7, 165:172] = 0
    rgba = np.dstack((rgb, alpha))
    photo_path = out_dir / f"photo-{key.lower()}.png"
    mask_path = out_dir / f"mask-{key.lower()}.png"
    Image.fromarray(rgba).save(photo_path)
    Image.fromarray(mask).save(mask_path)
    return photo_path.read_bytes(), mask_path.read_bytes()


def pair_entries(columns, row_first, row_second):
    return [{"first": [a, row_first], "second": [b, row_second]} for a, b in columns]


def main(target):
    out_dir = Path(target)
    out_dir.mkdir(parents=True, exist_ok=True)
    library = Library(str(out_dir / "library"))
    desk = Desk(library)
    pipe = Pipe.parse({
        "title": "Triple board demo pipe", "asset_code": "TB-DEMO",
        "length_mm": 2000, "diameter_mm": 190, "datum": "Inlet collar face",
        "operator": "Demo bench", "notes": "Synthetic three-photo repeat-point material.",
    }, synthetic=True)
    pipe_record = desk.create(pipe.as_dict())
    run_record, _ = library.create_run(
        pipe_record["id"], pipe_record["revision"],
        Run.parse({"title": "Three-stop repeat run", "direction": "with-station",
                   "started_at": "2026-12-01T09:00:00+00:00", "access": "Inlet collar"}),
    )
    pipe_record = library.get_pipe(pipe_record["id"])

    capture_ids = []
    current = pipe_record
    for key in ("A", "B", "C"):
        photo, mask = render_photo(key, out_dir)
        geometry = Capture.parse({
            "title": f"Photo {key}",
            "captured_at": f"2026-12-01T09:0{('A', 'B', 'C').index(key)}:00+00:00",
            "station_mm": STATIONS[key], "axial_span_mm": AXIAL, "clock_deg": CENTRE_CLOCK[key],
            "arc_deg": ARC, "role": "wall", "lighting": "bench lamp",
        }, pipe, synthetic=True)
        imported = prepare_import(BytesIO(photo), f"{key.lower()}.png", BytesIO(mask), f"{key.lower()}-mask.png")
        saved, revision = library.create_capture(current["id"], current["revision"],
                                                  run_record["id"], geometry, imported)
        capture_ids.append(saved["id"])
        current = library.get_pipe(current["id"])
    pipe_record = current

    board_args = {
        "clock_band_deg": 2.0,
        "preference": "legacy",
        "board_pairs": {
            "AB": pair_entries(AB_COLS, *ROWS["AB"]),
            "AC": pair_entries(AC_COLS, *ROWS["AC"]),
            "BC": pair_entries(BC_COLS, *ROWS["BC"]),
        },
        "legacy_points": [
            {"photo": "B", "x": 148, "y": 10, "label": "B ledger (148,10)"},
            {"photo": "C", "x": 83, "y": 65, "label": "C ledger (83,65)"},
        ],
        "board_witness_points": [
            {"photo": "B", "x": 148, "y": 10, "label": "Witness W1"},
            {"photo": "B", "x": 152, "y": 10, "label": "Witness W2"},
        ],
        "witness_origins": [{"x": 148, "y": 10}, {"x": 152, "y": 10}],
    }
    request = {"operation": "repeat-board", "capture_ids": capture_ids, "args": board_args}
    preview = desk.preview(pipe_record["id"], request)
    print("Preview summary:")
    print(json.dumps(preview["summary"], indent=2, ensure_ascii=False))
    assert preview["summary"]["legacy_points_kept"] == 2
    assert preview["summary"]["total_matched_pairs"] == 9
    assert preview["summary"]["witness_state"] == "signed"

    save_request = {**request, "title": "Adopted triple board", "revision": pipe_record["revision"]}
    saved = desk.save(pipe_record["id"], save_request)
    reading_id = saved["reading"]["id"]
    pipe_record = library.get_pipe(pipe_record["id"])
    replay = desk.replay(pipe_record["id"], reading_id)
    print("Replay matched:", replay["matched"], replay["verified"])
    assert replay["matched"]

    # Receiver-side independent check of the two witness points on photo B.
    witness_points = saved["reading"]["coordinates"]["board_witness_points"]
    witness_request = {
        "operation": "board-witness",
        "capture_ids": [capture_ids[1]],
        "args": {
            "witness_radius_mm": WITNESS_RADIUS_MM,
            "board_witness_points": [
                {"board_station_mm": point["board_station_mm"], "clock_deg": point["clock_deg"],
                 "label": point["label"]}
                for point in witness_points
            ],
            "witness_origins": [{"x": 148, "y": 10}, {"x": 152, "y": 10}],
        },
    }
    witness_preview = desk.preview(pipe_record["id"], witness_request)
    print("Witness check:", witness_preview["summary"])
    assert witness_preview["summary"]["witness_state"] == "signed"

    # A single dark point between both board positions must not sign both.
    bad_request = {
        **witness_request,
        "args": {**witness_request["args"], "witness_origins": [{"x": 150, "y": 10}]},
    }
    bad_preview = desk.preview(pipe_record["id"], bad_request)
    print("Single-origin check:", bad_preview["summary"])
    assert bad_preview["summary"]["witness_state"] == "retreat"

    archive, manifest = __import__("conduit.packets", fromlist=["issue"]).issue(
        library, pipe_record, saved["reading"], include_originals=True)
    (out_dir / "adopted-board-packet.zip").write_bytes(archive.raw)
    print("Issued packet with", len(manifest["members"]), "members ->", out_dir / "adopted-board-packet.zip")
    print("Pareto alternatives:")
    for option in saved["reading"]["extra"]["closure_options"]:
        print(" ", option)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 scripts/demo_triple_board.py <empty-data-directory>")
    main(sys.argv[1])
