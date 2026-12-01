#!/usr/bin/env python3 -I
"""End-to-end checks for the wall cell grid and repeat darkening workbench."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from conduit.web import create_app


def main():
    tmp = tempfile.mkdtemp(prefix="conduit-cell-check-")
    app = create_app(Path(tmp))
    client = app.test_client()

    created = client.post("/api/cell-demo").get_json()
    survey = created["survey"]
    pipe_id = survey["id"]
    print("survey:", survey["title"], "captures:", len(survey["captures"]))

    tools = {item["key"]: item for item in client.get("/api/tools").get_json()["tools"]}
    assert "cell-grid-builder" in tools and "repeat-cell-darkening" in tools

    captures = survey["captures"]
    old_ids = [c["id"] for c in captures if c["run_id"] == captures[0]["run_id"]]
    new_id = [c["id"] for c in captures if c["run_id"] != captures[0]["run_id"]][0]
    assert len(old_ids) == 2 and new_id
    print("old:", old_ids, "new:", new_id)

    builder_args = {
        "band_start_mm": 200, "band_end_mm": 216, "band_begin_deg": 358, "band_sweep_deg": 4,
        "cell_width_mm": 4, "cell_angle_deg": 4, "axial_offsets_mm": [0, 1, 2, 3],
        "legacy_frames": [{
            "name": "Registered small frame", "station_from_mm": 205.25, "station_to_mm": 206.75,
            "angle_from_deg": 358, "angle_to_deg": 362,
        }],
    }
    preview = client.post(f"/api/surveys/{pipe_id}/preview", json={
        "operation": "cell-grid-builder", "capture_ids": old_ids, "args": builder_args,
    })
    assert preview.status_code == 200, preview.get_json()
    result = preview.get_json()
    print("builder summary:", json.dumps(result["summary"], indent=2))
    print("candidate offsets:", json.dumps(result["extra"]["candidate_offsets"], indent=2))
    print("legacy frames:", json.dumps(result["extra"]["legacy_frames"], indent=2))
    print("tradeoff notes:", result["extra"]["tradeoff_notes"])
    print("margins:", json.dumps(result["extra"]["margins"], indent=2))

    save = client.post(f"/api/surveys/{pipe_id}/readings", json={
        "operation": "cell-grid-builder", "capture_ids": old_ids, "args": builder_args,
        "title": "Adopted 4 mm grid", "revision": survey["revision"],
    })
    assert save.status_code == 201, save.get_json()
    grid_reading = save.get_json()["reading"]
    grid_id = grid_reading["id"]
    print("saved grid:", grid_id)

    # Probe a cell for provenance.
    first_complete = next(row for row in grid_reading["rows"] if row["complete"])
    probe = client.post(f"/api/surveys/{pipe_id}/readings/{grid_id}/probe",
                        json={"row": first_complete["row"], "column": first_complete["column"]})
    assert probe.status_code == 200, probe.get_json()
    print("cell probe:", json.dumps(probe.get_json()["point"], indent=2)[:900])

    # Replay determinism.
    replay = client.get(f"/api/surveys/{pipe_id}/readings/{grid_id}/replay").get_json()
    print("grid replay matched:", replay["matched"], replay["verified"])
    assert replay["matched"]

    dark_args = {
        "cell_grid_reading_id": grid_id, "new_capture_id": new_id, "dark_threshold": 0.30,
        "band_start_mm": 200, "band_end_mm": 216, "band_begin_deg": 358, "band_sweep_deg": 4,
        "cell_width_mm": 4, "cell_angle_deg": 4,
    }
    dark_preview = client.post(f"/api/surveys/{pipe_id}/preview", json={
        "operation": "repeat-cell-darkening", "capture_ids": [*old_ids, new_id], "args": dark_args,
    })
    assert dark_preview.status_code == 200, dark_preview.get_json()
    dark = dark_preview.get_json()
    print("dark summary:", json.dumps(dark["summary"], indent=2))
    print("state areas:", json.dumps(dark["extra"]["state_areas_mm2"], indent=2))
    for row in dark["rows"]:
        print(row["cell"], row["verdict"], "lo", row["confirmed_lower_mm2"],
              "up", row["possible_upper_mm2"], row["states"])

    survey_now = client.get(f"/api/surveys/{pipe_id}").get_json()["survey"]
    dark_save = client.post(f"/api/surveys/{pipe_id}/readings", json={
        "operation": "repeat-cell-darkening", "capture_ids": [*old_ids, new_id], "args": dark_args,
        "title": "New darkening on adopted grid", "revision": survey_now["revision"],
    })
    assert dark_save.status_code == 201, dark_save.get_json()
    dark_reading = dark_save.get_json()["reading"]
    replay2 = client.get(f"/api/surveys/{pipe_id}/readings/{dark_reading['id']}/replay")
    assert replay2.status_code == 200, replay2.get_json()
    replay2 = replay2.get_json()
    print("dark replay matched:", replay2["matched"], replay2["verified"])
    assert replay2["matched"]

    dark_probe = client.post(
        f"/api/surveys/{pipe_id}/readings/{dark_reading['id']}/probe",
        json={"row": 0, "column": 1},
    )
    assert dark_probe.status_code == 200, dark_probe.get_json()
    print("dark cell probe:", json.dumps(dark_probe.get_json()["point"], indent=2)[:1200])

    # Forced offset path.
    forced = client.post(f"/api/surveys/{pipe_id}/preview", json={
        "operation": "cell-grid-builder", "capture_ids": old_ids,
        "args": {**builder_args, "forced_offset_mm": 0},
    })
    assert forced.status_code == 200, forced.get_json()
    print("forced offset 0 summary:", forced.get_json()["summary"])

    # Genuine non-dominated conflict: offset 2 maximises area but crosses the frame, offset 0 keeps it.
    conflict = client.post(f"/api/surveys/{pipe_id}/preview", json={
        "operation": "cell-grid-builder", "capture_ids": old_ids,
        "args": {**builder_args, "axial_offsets_mm": [2, 0]},
    })
    assert conflict.status_code == 200, conflict.get_json()
    body = conflict.get_json()
    assert body["summary"]["adopted_offset_mm"] == 2.0
    assert body["summary"]["legacy_frames_crossing"] == 1
    assert body["extra"]["tradeoff_notes"], "expected an explicit area-vs-frame tradeoff note"
    print("tradeoff conflict note:", body["extra"]["tradeoff_notes"][0])

    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
