"""Unit tests for the three-photo repeat-point board engine."""

import unittest

import numpy as np

from conduit.intake import Detector
from conduit.geometry import Placement
from conduit.result import Source, Workspace
from conduit.triple_board import (
    MAX_SHIFT_MM, STATION_TOLERANCE_MM, WITNESS_RADIUS_MM,
    build_board, check_board_witness, first_pass_witness,
)
from conduit.imaging.values import InputError

WIDTH, HEIGHT = 200, 120
ARC = 120.0
AXIAL = 200.0

AB_COLS = [(144, 144), (168, 168), (49, 41), (67, 59), (87, 79), (111, 103), (139, 131)]
AC_COLS = [(48, 48), (74, 74), (100, 100), (125, 125), (147, 139), (168, 160)]
BC_COLS = [(51, 51), (83, 83), (121, 121)]
ROWS = {"AB": (50, 10), "AC": (94, 14), "BC": (105, 65)}

AB = [((a, ROWS["AB"][0]), (b, ROWS["AB"][1])) for a, b in AB_COLS]
AC = [((a, ROWS["AC"][0]), (b, ROWS["AC"][1])) for a, b in AC_COLS]
BC = [((a, ROWS["BC"][0]), (b, ROWS["BC"][1])) for a, b in BC_COLS]

DARK_SPOTS = {
    "A": [(x, ROWS["AB"][0]) for x, _ in AB_COLS] + [(x, ROWS["AC"][0]) for x, _ in AC_COLS],
    "B": [(x, ROWS["AB"][1]) for _, x in AB_COLS]
         + [(x, ROWS["BC"][0]) for x, _ in BC_COLS] + [(148, 10), (152, 10)],
    "C": [(x, ROWS["AC"][1]) for _, x in AC_COLS] + [(x, ROWS["BC"][1]) for _, x in BC_COLS],
}

CENTRE_CLOCK = {"A": 320.0, "B": 0.0, "C": 40.0}


def make_source(key, station, *, gaps=(), reverse_axial=False, reverse_clock=False, spots=None):
    rgb = np.full((HEIGHT, WIDTH, 3), 150, dtype=np.uint8)
    valid = np.ones((HEIGHT, WIDTH), dtype=bool)
    for x, y in (spots if spots is not None else DARK_SPOTS[key]):
        rgb[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = 18
    for x, y, dx, dy in gaps:
        valid[max(0, y - dy):y + dy + 1, max(0, x - dx):x + dx + 1] = False
    reason = np.where(valid, 0, 2).astype(np.uint8)
    detector = Detector(rgb, valid, reason, None)
    place = Placement(WIDTH, HEIGHT, station, AXIAL, CENTRE_CLOCK[key], ARC,
                      np.pi * 190.0, reverse_axial, reverse_clock)
    item = {
        "id": f"cap-{key.lower()}",
        "geometry": {"title": f"Photo {key}", "synthetic": True},
        "source": {"width": WIDTH, "height": HEIGHT},
        "run_id": "run-1",
    }
    return Source(item, detector, place)


def pair_payload(pairs):
    return {key: [{"first": [a, ra], "second": [b, rb]} for (a, ra), (b, rb) in entries]
            for key, entries in pairs.items()}


def board_args(*, preference="legacy", witness_origins=None, gaps=None, legacy=True):
    sources = [make_source(key, station, gaps=(gaps or {}).get(key, ()))
               for key, station in (("A", 500.0), ("B", 1000.0), ("C", 1500.0))]
    args = {
        "board_pairs": pair_payload({"AB": AB, "AC": AC, "BC": BC}),
        "clock_band_deg": 2.0,
        "preference": preference,
        "board_witness_points": [
            {"photo": "B", "x": 148, "y": 10, "label": "Witness 1"},
            {"photo": "B", "x": 152, "y": 10, "label": "Witness 2"},
        ],
    }
    if legacy:
        args["legacy_points"] = [
            {"photo": "B", "x": 148, "y": 10, "label": "B ledger"},
            {"photo": "C", "x": 83, "y": 65, "label": "C ledger"},
        ]
    if witness_origins is not None:
        args["witness_origins"] = [{"x": x, "y": y} for x, y in witness_origins]
    return sources, Workspace({"length_mm": 2000.0}, sources, [], args)

class TripleBoardTests(unittest.TestCase):
    def test_sample_adopts_legacy_preserving_scheme(self):
        sources, ctx = board_args(witness_origins=[(148, 10), (152, 10)])
        reading = build_board(ctx)
        summary = reading.summary
        self.assertEqual(summary["adopted_delta_b_mm"], 0.0)
        self.assertEqual(summary["adopted_delta_c_mm"], 0.0)
        self.assertEqual((summary["matched_pairs_ab"], summary["matched_pairs_ac"],
                          summary["matched_pairs_bc"]), (2, 4, 3))
        self.assertEqual(summary["total_matched_pairs"], 9)
        self.assertEqual(summary["legacy_points_kept"], 2)
        self.assertEqual(summary["legacy_points_reissued"], 0)
        self.assertEqual(summary["witness_state"], "signed")
        self.assertEqual(summary["station_tolerance_mm"], STATION_TOLERANCE_MM)
        self.assertLessEqual(MAX_SHIFT_MM, 12.0)

    def test_pareto_alternative_recovers_ten_pairs_but_moves_legacy(self):
        _, ctx = board_args(preference="pairs", witness_origins=[(148, 10), (152, 10)])
        reading = build_board(ctx)
        # The 8 mm move appears as the 7.75–8.25 plateau; the representative is
        # the smallest ledger move closing the same ten-pair matching pattern.
        self.assertGreaterEqual(reading.summary["adopted_delta_b_mm"], 7.75)
        self.assertLessEqual(reading.summary["adopted_delta_b_mm"], 8.0)
        self.assertGreaterEqual(reading.summary["adopted_delta_c_mm"], 7.75)
        self.assertLessEqual(reading.summary["adopted_delta_c_mm"], 8.0)
        self.assertEqual(reading.summary["total_matched_pairs"], 10)
        self.assertEqual(reading.summary["legacy_points_kept"], 0)
        self.assertEqual(reading.summary["legacy_points_reissued"], 2)
        options = reading.extra["closure_options"]
        self.assertTrue(any(row["on_pareto_frontier"] and row["total_pairs"] == 9 for row in options))
        self.assertTrue(any(row["on_pareto_frontier"] and row["total_pairs"] == 10 for row in options))
        for row in options:
            self.assertLessEqual(abs(row["delta_b_mm"]), 12.0)
            self.assertLessEqual(abs(row["delta_c_mm"]), 12.0)

    def test_reissue_threshold_is_one_millimetre(self):
        _, ctx = board_args()
        reading = build_board(ctx)
        for point in reading.extra["legacy_positions"]:
            self.assertEqual(point["disposition"], "kept")
            self.assertLessEqual(abs(point["station_adjustment_mm"]), 1.0)

    def test_every_accepted_pair_uses_distinct_origins_and_closes(self):
        _, ctx = board_args()
        reading = build_board(ctx)
        accepted = [row for row in reading.rows if row["accepted_pair"]]
        self.assertGreaterEqual(len(accepted), 6)
        for pair_key in ("AB", "AC", "BC"):
            rows = [row for row in accepted if row["photo_pair"] == pair_key]
            self.assertGreaterEqual(len(rows), 2)
            first_positions = [tuple(row["first_xy"]) for row in rows]
            second_positions = [tuple(row["second_xy"]) for row in rows]
            self.assertEqual(len(set(first_positions)), len(first_positions))
            self.assertEqual(len(set(second_positions)), len(second_positions))
            for row in rows:
                self.assertLessEqual(abs(row["station_residual_mm"]), 0.25 + 1e-9)
                self.assertLessEqual(abs(row["clock_residual_deg"]), 2.0)

    def test_repeated_origin_in_one_pair_is_rejected(self):
        sources, ctx = board_args()
        duplicated = [{"first": [144, 50], "second": [144, 10]},
                      {"first": [144, 50], "second": [168, 10]}]
        ctx.args["board_pairs"]["AB"] = duplicated
        with self.assertRaises(InputError):
            build_board(ctx)

    def test_clock_band_violation_is_rejected(self):
        sources, ctx = board_args()
        ctx.args["board_pairs"]["BC"] = [
            {"first": [51, 65], "second": [51, 65]},
            {"first": [83, 65], "second": [83, 20]},
        ]
        with self.assertRaises(InputError):
            build_board(ctx)

    def test_unmeasured_candidate_cannot_close(self):
        # Mask every B endpoint offered for AB, so AB can never reach two pairs.
        gaps = {"B": tuple((x, 10, 2, 2) for _, x in
                           [(a, b) for a, b in AB_COLS])}
        sources, ctx = board_args(gaps=gaps)
        with self.assertRaises(InputError):
            build_board(ctx)

    def test_witness_needs_two_distinct_origins(self):
        sources, _ = board_args()
        place_b = sources[1].placement
        station = place_b.station + (148 - (WIDTH - 1) / 2) * place_b.axial_mm_per_px
        _, clock = place_b.physical(148, 10)
        target = [
            {"label": "W1", "board_station_mm": station, "clock_deg": clock, "clock": "12:00"},
            {"label": "W2", "board_station_mm": station + 4.0, "clock_deg": clock, "clock": "12:00"},
        ]
        result = first_pass_witness({key: sources[i] for i, key in enumerate(("A", "B", "C"))},
                                    target, [{"x": 150, "y": 10}])
        self.assertEqual(result["state"], "retreat")
        self.assertIn("single origin", result["reason"])
    def test_witness_evidence_gap_when_aperture_may_hide_second_point(self):
        # A gap covers the W2 aperture; only one origin is available for W1.
        gaps = {"B": ((152, 10, 3, 3),)}
        sources, _ = board_args(gaps=gaps)
        place_b = sources[1].placement
        station1 = place_b.station + (148 - (WIDTH - 1) / 2) * place_b.axial_mm_per_px
        _, clock = place_b.physical(148, 10)
        station2 = place_b.station + (152 - (WIDTH - 1) / 2) * place_b.axial_mm_per_px
        target = [
            {"label": "W1", "board_station_mm": station1, "clock_deg": clock, "clock": "12:00"},
            {"label": "W2", "board_station_mm": station2, "clock_deg": clock, "clock": "12:00"},
        ]
        result = first_pass_witness({key: sources[i] for i, key in enumerate(("A", "B", "C"))},
                                    target, [{"x": 148, "y": 10}])
        self.assertEqual(result["state"], "evidence-gap")

    def test_witness_retreats_when_fully_measured_aperture_has_no_point(self):
        # No masks; point the apertures at empty wall with one origin far away.
        sources, _ = board_args()
        place_b = sources[1].placement
        _, clock = place_b.physical(148, 10)
        station = place_b.station - 60.0
        target = [
            {"label": "W1", "board_station_mm": station, "clock_deg": clock, "clock": "12:00"},
            {"label": "W2", "board_station_mm": station + 4.0, "clock_deg": clock, "clock": "12:00"},
        ]
        result = first_pass_witness({key: sources[i] for i, key in enumerate(("A", "B", "C"))},
                                    target, [{"x": 148, "y": 10}])
        self.assertEqual(result["state"], "retreat")

    def test_witness_signs_with_two_distinct_origins(self):
        sources, _ = board_args()
        place_b = sources[1].placement
        station1 = place_b.station + (148 - (WIDTH - 1) / 2) * place_b.axial_mm_per_px
        station2 = place_b.station + (152 - (WIDTH - 1) / 2) * place_b.axial_mm_per_px
        _, clock = place_b.physical(148, 10)
        target = [
            {"label": "W1", "board_station_mm": station1, "clock_deg": clock, "clock": "12:00"},
            {"label": "W2", "board_station_mm": station2, "clock_deg": clock, "clock": "12:00"},
        ]
        result = first_pass_witness({key: sources[i] for i, key in enumerate(("A", "B", "C"))},
                                    target, [{"x": 148, "y": 10}, {"x": 152, "y": 10}])
        self.assertEqual(result["state"], "signed")
        self.assertEqual(len(result["assignment"]), 2)

    def test_receiver_witness_check_on_new_photo(self):
        sources, _ = board_args()
        new_photo = sources[1]
        place = new_photo.placement
        station1 = place.station + (148 - (WIDTH - 1) / 2) * place.axial_mm_per_px
        station2 = place.station + (152 - (WIDTH - 1) / 2) * place.axial_mm_per_px
        _, clock = place.physical(148, 10)
        ctx = Workspace({}, [new_photo], [], {
            "witness_radius_mm": WITNESS_RADIUS_MM,
            "board_witness_points": [
                {"board_station_mm": station1, "clock_deg": clock, "label": "W1"},
                {"board_station_mm": station2, "clock_deg": clock, "label": "W2"},
            ],
            "witness_origins": [{"x": 148, "y": 10}, {"x": 152, "y": 10}],
        })
        reading = check_board_witness(ctx)
        self.assertEqual(reading.summary["witness_state"], "signed")
        self.assertEqual(reading.drawing.ndim, 3)

    def test_no_closure_when_pair_has_fewer_than_two_pairs(self):
        sources, ctx = board_args()
        ctx.args["board_pairs"]["BC"] = [{"first": [51, 65], "second": [51, 65]}]
        with self.assertRaises(InputError):
            build_board(ctx)

    def test_reversed_axes_still_close_through_physical_coordinates(self):
        # B reverses both axes; its column/row for the same physical points mirror,
        # but physical station/clock residuals must still close at zero adjustment.
        mirrored_b_spots = [(WIDTH - 1 - x, HEIGHT - 1 - y) for x, y in DARK_SPOTS["B"]]
        sources = [
            make_source("A", 500.0),
            make_source("B", 1000.0, reverse_axial=True, reverse_clock=True, spots=mirrored_b_spots),
            make_source("C", 1500.0),
        ]
        # Mirror B coordinates for both AB and BC endpoints.
        b_ab = [((a, 50), (WIDTH - 1 - b, HEIGHT - 1 - 10)) for a, b in AB_COLS]
        b_bc = [((WIDTH - 1 - xb, HEIGHT - 1 - 105), (xc, 65)) for xb, xc in BC_COLS]
        args = {
            "board_pairs": {"AB": [{"first": list(p1), "second": list(p2)} for p1, p2 in b_ab],
                            "AC": pair_payload({"AC": AC})["AC"],
                            "BC": [{"first": list(p1), "second": list(p2)} for p1, p2 in b_bc]},
            "clock_band_deg": 2.0, "preference": "legacy",
            "board_witness_points": [], "legacy_points": [],
        }
        ctx = Workspace({"length_mm": 2000.0}, sources, [], args)
        reading = build_board(ctx)
        zero_cluster = next(row for row in reading.extra["closure_options"]
                            if row["delta_b_mm"] == 0.0 and row["delta_c_mm"] == 0.0)
        # The zero-adjustment physical closure remains available on reversed axes.
        self.assertGreaterEqual(zero_cluster["pairs_ab"], 2)
        self.assertGreaterEqual(zero_cluster["pairs_ac"], 2)
        self.assertGreaterEqual(zero_cluster["pairs_bc"], 2)

    def test_entry_photo_keeps_single_zero(self):
        _, ctx = board_args()
        reading = build_board(ctx)
        self.assertEqual(reading.coordinates["adopted_adjustments_mm"]["A"], 0.0)
        for option in reading.extra["closure_options"]:
            # A never appears as a free adjustment; only B and C move.
            self.assertIn("delta_b_mm", option)
            self.assertIn("delta_c_mm", option)

    def test_board_points_trace_cross_photo_overlap(self):
        _, ctx = board_args(witness_origins=[(148, 10), (152, 10)])
        reading = build_board(ctx)
        board_points = reading.extra["board_points"]
        # The sample has no physical point visible in all three photos, but
        # every board point must trace to measured origins in two photos.
        self.assertTrue(all(len(item["photos"]) == 2 for item in board_points))
        self.assertLessEqual(len(board_points), reading.summary["total_matched_pairs"])
        pair_photos = {point["photos"] for point in board_points}
        self.assertEqual(pair_photos, {"AB", "AC", "BC"})


if __name__ == "__main__":
    unittest.main()
