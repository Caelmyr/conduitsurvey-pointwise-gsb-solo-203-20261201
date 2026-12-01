"""Three-photo repeat-point registration board with closed station adjustments.

Unlike the two-photo camera registration tool, this module solves a single
three-way closure: the entry photo keeps its zero station, while each of the
other two photos receives one whole-photo station adjustment.  Every
correspondence comes from measured original-image points supplied by the
reviewer; nothing is inferred from appearance.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from math import hypot

import numpy as np
from PIL import Image, ImageDraw

from .geometry import clock_label, signed_angle
from .imaging.render import checker_raw
from .imaging.values import InputError, mapping, rounded, sequence, text_value, value_range
from .measure import marked, point_read
from .result import Reading, source_coordinates

# A keeps the entry zero; B and C may each move at most this much (mm).
MAX_SHIFT_MM = 12.0
# Two points are only the same physical point once their stations agree within
# this fraction of a millimetre after the whole-photo adjustment.
STATION_TOLERANCE_MM = 0.25
# Station adjustments are offered on the ledger grid.
GRID_MM = 0.25
# Legacy ledger positions stay valid when the whole-photo move is at most this.
REISSUE_LIMIT_MM = 1.0
# A measured origin may witness a board point when within this physical radius.
WITNESS_RADIUS_MM = 2.1
# Each photo pair needs at least this many distinct, genuinely measured pairs.
MIN_PAIR_MATCHES = 2
MAX_PAIR_CANDIDATES = 60
MAX_WITNESS_ORIGINS = 24
PAIR_ORDER = (("A", "B"), ("A", "C"), ("B", "C"))
PHOTO_KEYS = ("A", "B", "C")


def _photo_index(sources):
    if len(sources) != 3:
        raise InputError("The repeat-point board needs exactly three source photographs.")
    return {key: sources[index] for index, key in enumerate(PHOTO_KEYS)}


def _origin(raw, label, low, high):
    point = sequence(raw, label, 2, 2)
    x = value_range(point[0], f"{label} column", low[0], high[0])
    y = value_range(point[1], f"{label} row", low[1], high[1])
    return float(x), float(y)


def _pair_payload(raw):
    data = mapping(raw, "Three-photo board request")
    board_pairs = mapping(data.get("board_pairs"), "Board pair candidates")
    parsed = {}
    for first, second in PAIR_ORDER:
        key = f"{first}{second}"
        entries = sequence(board_pairs.get(key), f"{key} candidate points", 1, MAX_PAIR_CANDIDATES)
        parsed[key] = [mapping(entry, f"{key} candidate") for entry in entries]
    return data, parsed


@dataclass(frozen=True)
class Candidate:
    pair: str
    index: int
    first: tuple
    second: tuple


@dataclass
class PairGeometry:
    key: str
    first: object
    second: object
    candidates: list
    # Nominal axial coordinate of each endpoint in its own frame (mm).
    axial_first: np.ndarray
    axial_second: np.ndarray
    clock_first: np.ndarray
    clock_second: np.ndarray
    measured: np.ndarray
    # Nominal station separation between the two photo centres (mm).
    nominal_gap: float

    def station_residual(self, candidate_index, delta_first, delta_second):
        # The adjustment is the correction added to each photo's own station.
        # A same physical point must satisfy corrected second station minus
        # corrected first station equalling the nominal centre gap.
        i = candidate_index
        return ((self.axial_second[i] + delta_second)
                - (self.axial_first[i] + delta_first) - self.nominal_gap)

    def clock_residual(self, candidate_index):
        return signed_angle(self.clock_first[candidate_index] - self.clock_second[candidate_index])


def _axial_and_clock(place, x, y):
    station, clock = place.physical(x, y)
    return float(station), float(clock)


def _measured_pixel(source, x, y):
    col, row = int(round(x)), int(round(y))
    height, width = source.detector.shape
    if not (0 <= col < width and 0 <= row < height):
        return False
    return bool(source.detector.valid[row, col])


def build_pair_geometry(sources, raw_pairs, clock_tolerance):
    photos = _photo_index(sources)
    geometry = {}
    for first_key, second_key in PAIR_ORDER:
        pair_key = first_key + second_key
        first, second = photos[first_key], photos[second_key]
        place_first, place_second = first.placement, second.placement
        limits_first = (place_first.width - 0.5, place_first.height - 0.5)
        limits_second = (place_second.width - 0.5, place_second.height - 0.5)
        candidates, axial_first, axial_second = [], [], []
        clock_first, clock_second, measured_flags = [], [], []
        seen_first, seen_second = set(), set()
        for index, entry in enumerate(raw_pairs[pair_key]):
            p_first = _origin(entry.get("first"), f"{pair_key} first point", (-0.5, -0.5), limits_first)
            p_second = _origin(entry.get("second"), f"{pair_key} second point", (-0.5, -0.5), limits_second)
            if p_first in seen_first:
                raise InputError(f"{pair_key} reuses one original point twice; each origin can only pair once.")
            if p_second in seen_second:
                raise InputError(f"{pair_key} reuses one original point twice; each origin can only pair once.")
            seen_first.add(p_first)
            seen_second.add(p_second)
            station_first, clock_a = _axial_and_clock(place_first, *p_first)
            station_second, clock_b = _axial_and_clock(place_second, *p_second)
            clock_gap = float(signed_angle(clock_a - clock_b))
            if abs(clock_gap) > clock_tolerance:
                raise InputError(
                    f"{pair_key} candidate {index + 1} sits {abs(clock_gap):.2f}° off the shared clock band "
                    f"(limit {clock_tolerance:g}°)."
                )
            is_measured = (_measured_pixel(first, *p_first) and _measured_pixel(second, *p_second))
            candidates.append(Candidate(pair_key, index, p_first, p_second))
            axial_first.append(station_first)
            axial_second.append(station_second)
            clock_first.append(clock_a)
            clock_second.append(clock_b)
            measured_flags.append(is_measured)
        geometry[pair_key] = PairGeometry(
            pair_key, first, second, candidates,
            np.asarray(axial_first), np.asarray(axial_second),
            np.asarray(clock_first), np.asarray(clock_second),
            np.asarray(measured_flags, dtype=bool),
            float(place_second.station - place_first.station),
        )
    return photos, geometry


def _tolerance_edges(geo, delta_first, delta_second):
    """Return candidate indices whose station residual closes within 0.25 mm."""
    edges = []
    for index in range(len(geo.candidates)):
        if not geo.measured[index]:
            continue
        residual = geo.station_residual(index, delta_first, delta_second)
        if abs(residual) <= STATION_TOLERANCE_MM + 1e-9:
            edges.append(index)
    return edges


def _maximum_matching(edges_by_left):
    """Maximum bipartite cardinality; left and right indices are candidate slots."""
    right_owner = {}

    def augment(left, seen_rights):
        for right in edges_by_left.get(left, ()):
            if right in seen_rights:
                continue
            seen_rights.add(right)
            if right not in right_owner or augment(right_owner[right], seen_rights):
                right_owner[right] = left
                return True
        return False

    for left in edges_by_left:
        augment(left, set())
    return len(right_owner)


def _pair_match(geo, delta_first, delta_second):
    kept = _tolerance_edges(geo, delta_first, delta_second)
    # Every candidate already uses distinct origins on each side, so the
    # bipartite graph is a plain matching; cardinality still enforces the rule.
    edges = {index: [index] for index in kept}
    matched = sorted(kept)
    return _maximum_matching(edges), matched, kept


def _grid_values():
    steps = int(MAX_SHIFT_MM / GRID_MM)
    return [round(index * GRID_MM, 4) for index in range(-steps, steps + 1)]


@dataclass
class Scheme:
    delta_b: float
    delta_c: float
    matches: dict
    matched_indices: dict
    total_matches: int
    shifts: tuple


def enumerate_schemes(geometry):
    feasible = []
    for delta_b in _grid_values():
        for delta_c in _grid_values():
            pair_deltas = {"AB": (0.0, delta_b), "AC": (0.0, delta_c), "BC": (delta_b, delta_c)}
            matches, matched_indices = {}, {}
            for first, second in PAIR_ORDER:
                key = first + second
                count, matched, _ = _pair_match(geometry[key], *pair_deltas[key])
                matches[key] = count
                matched_indices[key] = matched
            if any(matches[key] < MIN_PAIR_MATCHES for key in matches):
                continue
            feasible.append(Scheme(
                delta_b, delta_c, matches, matched_indices, sum(matches.values()),
                (abs(delta_b) + abs(delta_c), max(abs(delta_b), abs(delta_c))),
            ))
    if not feasible:
        raise InputError(
            "No closure keeps two distinct measured point pairs in every photo pair within 0.25 mm and the "
            "12 mm whole-photo adjustment limit."
        )
    return feasible


def _cluster_key(scheme):
    return (tuple(scheme.matches[key] for key in ("AB", "AC", "BC")),
            tuple(tuple(scheme.matched_indices[key]) for key in ("AB", "AC", "BC")))


def cluster_schemes(schemes):
    """Collapse grid plateaux: one representative per distinct matching pattern.

    The representative sits closest to the nominal zero corrections so the
    reported whole-photo move is the ledger move rather than a grid edge.
    """
    clusters = {}
    for scheme in schemes:
        key = _cluster_key(scheme)
        distance = (abs(scheme.delta_b) + abs(scheme.delta_c),
                    max(abs(scheme.delta_b), abs(scheme.delta_c)))
        incumbent = clusters.get(key)
        if incumbent is None or distance < incumbent.shifts:
            clusters[key] = scheme
    return sorted(clusters.values(), key=lambda item: item.shifts)


def parse_legacy(photos, data):
    legacy = []
    entries = sequence(data.get("legacy_points", []), "Legacy ledger points", 0, 12)
    for entry in entries:
        fields = mapping(entry, "Legacy ledger point")
        photo_key = fields.get("photo")
        if photo_key not in PHOTO_KEYS:
            raise InputError("Legacy points must name photo A, B or C.")
        place = photos[photo_key].placement
        x, y = _origin([fields.get("x"), fields.get("y")], f"Legacy point on {photo_key}", (-0.5, -0.5),
                       (place.width - 0.5, place.height - 0.5))
        station, clock = _axial_and_clock(place, x, y)
        legacy.append({
            "photo": photo_key, "x": x, "y": y,
            "nominal_station_mm": rounded(station, 5), "clock_deg": rounded(clock, 5),
            "clock": clock_label(clock), "label": text_value(
                fields.get("label", f"Legacy {photo_key}"), "Legacy point label", 60, required=False),
        })
    return legacy


def _legacy_status(legacy, delta_b, delta_c):
    shifts = {"A": 0.0, "B": delta_b, "C": delta_c}
    kept, reissued = [], []
    for point in legacy:
        move = shifts[point["photo"]]
        record = {
            **point,
            "station_adjustment_mm": rounded(move, 4),
            "revised_station_mm": rounded(point["nominal_station_mm"] + move, 5),
            "disposition": "kept" if abs(move) <= REISSUE_LIMIT_MM else "reissue",
        }
        (kept if record["disposition"] == "kept" else reissued).append(record)
    return kept, reissued

def _board_witness_points(photos, data):
    entries = sequence(data.get("board_witness_points", []), "Board witness points", 0, 2)
    if not entries:
        return []
    points = []
    for index, entry in enumerate(entries):
        fields = mapping(entry, "Board witness point")
        photo_key = fields.get("photo", "B")
        if photo_key not in PHOTO_KEYS:
            raise InputError("Board witness points must name photo A, B or C.")
        place = photos[photo_key].placement
        x, y = _origin([fields.get("x"), fields.get("y")], f"Witness point {index + 1} on {photo_key}",
                       (-0.5, -0.5), (place.width - 0.5, place.height - 0.5))
        station, clock = _axial_and_clock(place, x, y)
        points.append({
            "photo": photo_key, "x": x, "y": y,
            "board_station_mm": rounded(station, 5), "clock_deg": rounded(clock, 5),
            "clock": clock_label(clock),
            "label": text_value(fields.get("label", f"Witness {index + 1}"), "Witness label", 60, required=False),
        })
    photos_used = {point["photo"] for point in points}
    if len(photos_used) > 1:
        raise InputError("Both board witness points must be located on the same original photograph.")
    return points


def _witness_shift(point, delta_b, delta_c):
    return {"A": 0.0, "B": delta_b, "C": delta_c}[point["photo"]]


def _apply_witness_shift(witness_points, delta_b, delta_c):
    adjusted = []
    for point in witness_points:
        updated = dict(point)
        move = _witness_shift(point, delta_b, delta_c)
        updated["board_station_mm"] = rounded(point["board_station_mm"] + move, 5)
        adjusted.append(updated)
    return adjusted


def rank_clusters(clusters, legacy, preference):
    if preference not in ("legacy", "pairs"):
        raise InputError("The board preference must be 'legacy' or 'pairs'.")
    scored = []
    for scheme in clusters:
        kept, reissued = _legacy_status(legacy, scheme.delta_b, scheme.delta_c)
        scored.append((scheme, len(kept), len(reissued)))
    if preference == "legacy":
        scored.sort(key=lambda item: (-item[1], -item[0].total_matches, item[0].shifts))
    else:
        scored.sort(key=lambda item: (-item[0].total_matches, -item[1], item[0].shifts))
    # Pareto frontier over (legacy kept, total pairs).
    frontier = []
    for scheme, kept_count, reissued_count in scored:
        dominated = any(
            other is not scheme
            and other_kept >= kept_count
            and other.total_matches >= scheme.total_matches
            and (other_kept > kept_count or other.total_matches > scheme.total_matches)
            for other, other_kept, _ in scored
        )
        if not dominated:
            frontier.append((scheme, kept_count, reissued_count))
    return scored, frontier


def _candidate_rows(geometry, scheme):
    rows = []
    for key in ("AB", "AC", "BC"):
        geo = geometry[key]
        delta_first, delta_second = {
            "AB": (0.0, scheme.delta_b), "AC": (0.0, scheme.delta_c),
            "BC": (scheme.delta_b, scheme.delta_c),
        }[key]
        for index, candidate in enumerate(geo.candidates):
            station_gap = geo.station_residual(index, delta_first, delta_second)
            clock_gap = geo.clock_residual(index)
            rows.append({
                "photo_pair": key, "candidate": index + 1,
                "first_xy": [rounded(candidate.first[0], 3), rounded(candidate.first[1], 3)],
                "second_xy": [rounded(candidate.second[0], 3), rounded(candidate.second[1], 3)],
                "station_residual_mm": rounded(station_gap, 5),
                "clock_residual_deg": rounded(clock_gap, 5),
                "measured_origin": bool(geo.measured[index]),
                "accepted_pair": index in scheme.matched_indices[key],
            })
    return rows


def _global_points(geometry, scheme):
    """Assign stable board point numbers through the three-way overlap."""
    # Union-find over (pair, candidate index) accepted matches.
    nodes, parent = [], {}

    def find(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a, b):
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    for key in ("AB", "AC", "BC"):
        geo = geometry[key]
        for index in scheme.matched_indices[key]:
            candidate = geo.candidates[index]
            node_a = (key, "first", candidate.first)
            node_b = (key, "second", candidate.second)
            nodes.extend((node_a, node_b))
            union(node_a, node_b)
    groups = {}
    for node in dict.fromkeys(nodes):
        groups.setdefault(find(node), []).append(node)
    board_points = []
    for number, members in enumerate(sorted(groups.values(), key=lambda items: min(items)), 1):
        origins = {}
        for pair_key, side, xy in members:
            photo_key = pair_key[0] if side == "first" else pair_key[1]
            origins.setdefault(photo_key, xy)
        board_points.append({"board_point": number, "photos": "".join(sorted(origins)),
                             "origins": {key: [rounded(x, 3), rounded(y, 3)] for key, (x, y) in sorted(origins.items())}})
    return board_points


def _witness_aperture(source, station, clock, radius_mm):
    place = source.placement
    x, y = place.detector(station, clock)
    radius_x = radius_mm / place.axial_mm_per_px
    radius_y = radius_mm / place.arc_mm_per_px
    height, width = source.detector.shape
    cols = np.arange(max(0, int(np.floor(x - radius_x))), min(width, int(np.ceil(x + radius_x)) + 1))
    rows = np.arange(max(0, int(np.floor(y - radius_y))), min(height, int(np.ceil(y + radius_y)) + 1))
    if cols.size == 0 or rows.size == 0:
        return x, y, np.empty((0, 2), dtype=float), False
    grid_x, grid_y = np.meshgrid(cols, rows)
    stations, angles = place.physical(grid_x, grid_y)
    distance = np.hypot(stations - station,
                        np.radians(signed_angle(angles - clock)) * place.circumference / (2 * np.pi))
    inside = np.column_stack((grid_x[distance <= radius_mm], grid_y[distance <= radius_mm]))
    covered = bool(source.detector.valid[grid_y, grid_x].all())
    return x, y, inside, covered


def first_pass_witness(photos, witness_points, origins, witness_photo="B"):
    """Witness the board points on this original photo before transfer."""
    if len(witness_points) != 2:
        return {"state": "not-configured", "points": [],
                "reason": "Save two board witness points to run the original-photo check."}
    source = photos[witness_photo]
    place = source.placement
    parsed_origins = []
    for entry in origins:
        if isinstance(entry, Mapping):
            raw_point = [entry.get("x"), entry.get("y")]
        else:
            raw_point = entry
        x, y = _origin(raw_point, "Witness origin", (-0.5, -0.5),
                       (place.width - 0.5, place.height - 0.5))
        if not _measured_pixel(source, x, y):
            raise InputError("A witness origin lands on an unmeasured pixel; choose a point on the original.")
        station, clock = _axial_and_clock(place, x, y)
        parsed_origins.append({"x": x, "y": y, "station": station, "clock": clock})
    reports = []
    for target in witness_points:
        x_ap, y_ap, aperture, fully_covered = _witness_aperture(
            source, target["board_station_mm"], target["clock_deg"], WITNESS_RADIUS_MM)
        candidates = []
        for origin in parsed_origins:
            distance = hypot(origin["station"] - target["board_station_mm"],
                             np.radians(signed_angle(origin["clock"] - target["clock_deg"]))
                             * place.circumference / (2 * np.pi))
            if distance <= WITNESS_RADIUS_MM + 1e-9:
                candidates.append({**origin, "distance_mm": rounded(distance, 5)})
        reports.append({
            "label": target["label"], "board_station_mm": target["board_station_mm"],
            "clock": target["clock"], "aperture_xy": [rounded(x_ap, 3), rounded(y_ap, 3)],
            "aperture_pixels": int(len(aperture)), "aperture_fully_measured": fully_covered,
            "candidate_origins": sorted(candidates, key=lambda item: item["distance_mm"]),
        })
    assignment = assign_witnesses(reports)
    return {"state": assignment["state"], "points": reports, "assignment": assignment["assignment"],
            "reason": assignment["reason"]}


def assign_witnesses(reports):
    """Two board points must each get a different measured origin."""
    if len(reports) != 2:
        return {"state": "evidence-gap", "assignment": [], "reason": "Two board witness points are required."}
    options = [[(candidate["x"], candidate["y"]) for candidate in report["candidate_origins"]]
               for report in reports]
    for origin_a in options[0]:
        for origin_b in options[1]:
            if origin_a != origin_b:
                return {
                    "state": "signed",
                    "assignment": [
                        {"label": reports[0]["label"], "origin_xy": [rounded(origin_a[0], 3), rounded(origin_a[1], 3)]},
                        {"label": reports[1]["label"], "origin_xy": [rounded(origin_b[0], 3), rounded(origin_b[1], 3)]},
                    ],
                    "reason": "Both board points are witnessed by distinct measured origins on the original.",
                }
    shared = set(options[0]) & set(options[1])
    if shared:
        # The same dark spot lands inside both apertures: it must not sign two
        # different board positions, even if a hidden point could exist nearby.
        return {"state": "retreat", "assignment": [],
                "reason": "Only one dark point sits between the two board positions; a single origin cannot sign both."}
    missing = [report["label"] for report in reports if not report["candidate_origins"]]
    hidden = any(not report["aperture_fully_measured"] and not report["candidate_origins"]
                 for report in reports)
    if missing and hidden:
        return {"state": "evidence-gap", "assignment": [],
                "reason": "The original or its mask may still hide a second point inside a witness aperture; evidence is outstanding."}
    if hidden:
        return {"state": "evidence-gap", "assignment": [],
                "reason": "A witness aperture contains unmeasured pixels; a second point could be hidden, so evidence is outstanding."}
    if missing:
        return {"state": "retreat", "assignment": [],
                "reason": "A fully measured aperture contains no usable point within the witness radius; the board cannot be signed."}
    return {"state": "retreat", "assignment": [],
            "reason": "No distinct measured origins witness both board points within the witness radius."}


def draw_board(sources, geometry, scheme, witness_points):
    photos = _photo_index(sources)
    height, width = photos["B"].detector.shape
    strip = 26
    canvas_height = height * 3 + strip * 4
    canvas_width = width + strip * 2
    canvas = np.full((canvas_height, canvas_width, 3), 24, dtype=np.uint8)
    board_image = Image.fromarray(canvas)
    image = ImageDraw.Draw(board_image)
    palette = {"A": (102, 200, 245), "B": (166, 245, 219), "C": (255, 209, 136)}
    accepted_color = (126, 231, 135)
    rejected_color = (232, 120, 110)
    for position, key in enumerate(PHOTO_KEYS):
        source = photos[key]
        top = strip + position * (height + strip)
        board_image.paste(Image.fromarray(checker_raw(source.detector.rgb, source.detector.valid)), (strip, top))
        image.text((strip, top - 18), f"{key} · {source.name}", fill=palette[key])
        for pair_key in ("AB", "AC", "BC"):
            geo = geometry[pair_key]
            for index, candidate in enumerate(geo.candidates):
                if key not in pair_key:
                    continue
                xy = candidate.first if pair_key.index(key) == 0 else candidate.second
                x, y = xy[0] + strip, xy[1] + top
                is_accepted = index in scheme.matched_indices[pair_key]
                color = accepted_color if is_accepted else rejected_color
                radius = 6 if is_accepted else 4
                image.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=2)
                if is_accepted:
                    image.text((x + 7, y - 8), pair_key, fill=color)
    for point in witness_points:
        photo_key = point["photo"]
        top = strip + PHOTO_KEYS.index(photo_key) * (height + strip)
        place = photos[photo_key].placement
        x, y = place.detector(point["board_station_mm"], point["clock_deg"])
        x, y = x + strip, y + top
        image.ellipse((x - 9, y - 9, x + 9, y + 9), outline=(255, 255, 255), width=2)
        image.text((x + 11, y - 7), point["label"], fill=(255, 255, 255))
    return np.asarray(board_image)


def _witness_origins(data):
    raw = data.get("witness_origins")
    return sequence(raw, "Witness origins", 0, MAX_WITNESS_ORIGINS) if raw is not None else []


def build_board(ctx):
    sources = ctx.sources
    data, raw_pairs = _pair_payload(ctx.args)
    clock_tolerance = value_range(data.get("clock_band_deg", 2.0), "Clock band tolerance (deg)", 0.05, 30)
    preference = data.get("preference", "legacy")
    photos, geometry = build_pair_geometry(sources, raw_pairs, clock_tolerance)
    schemes = enumerate_schemes(geometry)
    clusters = cluster_schemes(schemes)
    legacy = parse_legacy(photos, data)
    scored, frontier = rank_clusters(clusters, legacy, preference)
    chosen, kept_count, reissued_count = scored[0]
    kept_legacy, reissued_legacy = _legacy_status(legacy, chosen.delta_b, chosen.delta_c)
    witness_nominal = _board_witness_points(photos, data)
    witness_points = _apply_witness_shift(witness_nominal, chosen.delta_b, chosen.delta_c)
    witness_photo = witness_points[0]["photo"] if witness_points else "B"
    witness = first_pass_witness(photos, witness_points, _witness_origins(data), witness_photo)
    rows = _candidate_rows(geometry, chosen)
    board_points = _global_points(geometry, chosen)
    drawing = draw_board(sources, geometry, chosen, witness_points)
    alternatives = [
        {
            "delta_b_mm": rounded(scheme.delta_b, 4), "delta_c_mm": rounded(scheme.delta_c, 4),
            "pairs_ab": scheme.matches["AB"], "pairs_ac": scheme.matches["AC"], "pairs_bc": scheme.matches["BC"],
            "total_pairs": scheme.total_matches, "legacy_kept": kept, "legacy_reissued": reissued,
            "on_pareto_frontier": any(scheme is item[0] for item in frontier),
        }
        for scheme, kept, reissued in scored
    ]
    summary = {
        "adopted_delta_b_mm": rounded(chosen.delta_b, 4),
        "adopted_delta_c_mm": rounded(chosen.delta_c, 4),
        "matched_pairs_ab": chosen.matches["AB"],
        "matched_pairs_ac": chosen.matches["AC"],
        "matched_pairs_bc": chosen.matches["BC"],
        "total_matched_pairs": chosen.total_matches,
        "board_points": len(board_points),
        "legacy_points_kept": kept_count,
        "legacy_points_reissued": reissued_count,
        "closure_grid_mm": GRID_MM,
        "station_tolerance_mm": STATION_TOLERANCE_MM,
        "witness_state": witness["state"],
        "preference": preference,
        "pareto_options": len(frontier),
    }
    explanation = (
        "Three-photo closure with photo A fixed at the single entry zero (delta A is always zero). "
        "B and C each receive one whole-photo station adjustment of at most 12 mm; pairs only count when "
        "measured origins close within 0.25 mm in station and the shared clock band. Each photo pair needs at "
        "least two distinct measured points and no origin is paired twice within one pair. Legacy positions "
        "beyond a 1 mm move are marked for reissue."
    )
    coordinates = {
        "kind": "triple-board",
        "capture_ids": [source.id for source in sources],
        "photo_keys": list(PHOTO_KEYS),
        "witness_radius_mm": WITNESS_RADIUS_MM,
        "board_witness_points": witness_points,
        "adopted_adjustments_mm": {"A": 0.0, "B": rounded(chosen.delta_b, 4), "C": rounded(chosen.delta_c, 4)},
    }
    extra = {
        "board_points": board_points,
        "legacy_positions": kept_legacy + reissued_legacy,
        "board_witness_report": witness,
        "closure_options": alternatives,
        "adopted_scheme": {
            "delta_b_mm": rounded(chosen.delta_b, 4), "delta_c_mm": rounded(chosen.delta_c, 4),
            "matched_indices": {key: chosen.matched_indices[key] for key in ("AB", "AC", "BC")},
        },
        "input_board_pairs": raw_pairs,
    }
    return Reading(
        "Triple-photo repeat-point board", explanation, summary, rows,
        ("photo_pair", "candidate", "first_xy", "second_xy", "station_residual_mm",
         "clock_residual_deg", "measured_origin", "accepted_pair"),
        drawing, {}, coordinates, extra,
    )


def check_board_witness(ctx):
    """Receiver-side check of the two board witness points on a new photo."""
    source = ctx.source
    data = mapping(ctx.args, "Board witness check")
    tolerance = value_range(data.get("witness_radius_mm", WITNESS_RADIUS_MM), "Witness radius (mm)", 0.1, 10)
    points = sequence(data.get("board_witness_points"), "Board witness points", 2, 2)
    origins = sequence(data.get("witness_origins"), "Measured witness origins", 0, MAX_WITNESS_ORIGINS)
    place = source.placement
    targets = []
    for index, entry in enumerate(points):
        fields = mapping(entry, "Board witness point")
        station = value_range(fields.get("board_station_mm"), f"Witness {index + 1} station",
                              place.start - 50, place.end + 50)
        clock = value_range(fields.get("clock_deg"), f"Witness {index + 1} clock", 0, 360) % 360
        targets.append({"label": text_value(fields.get("label", f"Witness {index + 1}"),
                                            "Witness label", 60, required=False),
                        "board_station_mm": rounded(station, 5), "clock_deg": rounded(clock, 5),
                        "clock": clock_label(clock)})
    parsed_origins = []
    for entry in origins:
        raw_point = [entry.get("x"), entry.get("y")] if isinstance(entry, Mapping) else entry
        x, y = _origin(raw_point, "Witness origin", (-0.5, -0.5),
                       (place.width - 0.5, place.height - 0.5))
        if not _measured_pixel(source, x, y):
            raise InputError("A witness origin lands on an unmeasured pixel; choose a point on the new original.")
        station, clock = _axial_and_clock(place, x, y)
        parsed_origins.append({"x": x, "y": y, "station": station, "clock": clock})
    reports = []
    for target in targets:
        x_ap, y_ap, aperture, fully_covered = _witness_aperture(
            source, target["board_station_mm"], target["clock_deg"], tolerance)
        candidates = []
        for origin in parsed_origins:
            distance = hypot(origin["station"] - target["board_station_mm"],
                             np.radians(signed_angle(origin["clock"] - target["clock_deg"]))
                             * place.circumference / (2 * np.pi))
            if distance <= tolerance + 1e-9:
                candidates.append({**origin, "distance_mm": rounded(distance, 5)})
        reports.append({
            "label": target["label"], "board_station_mm": target["board_station_mm"],
            "clock": target["clock"], "aperture_xy": [rounded(x_ap, 3), rounded(y_ap, 3)],
            "aperture_pixels": int(len(aperture)), "aperture_fully_measured": fully_covered,
            "candidate_origins": sorted(candidates, key=lambda item: item["distance_mm"]),
        })
    assignment = assign_witnesses(reports)
    image = marked(source)
    pen = ImageDraw.Draw(image)
    for report in reports:
        x, y = report["aperture_xy"]
        pen.ellipse((x - 9, y - 9, x + 9, y + 9), outline=(255, 255, 255), width=2)
        pen.text((x + 11, y - 7), report["label"], fill=(255, 255, 255))
        for candidate in report["candidate_origins"]:
            cx, cy = candidate["x"], candidate["y"]
            pen.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), outline=(126, 231, 135), width=2)
    return Reading(
        "Physical scale witness · board check",
        "An independently calibrated new photograph confirms the two board witness points. Each point needs a "
        "different measured origin within the witness radius; one dark point between two positions cannot sign both.",
        {"witness_radius_mm": rounded(tolerance, 4), "witness_state": assignment["state"],
         "origin_count": len(parsed_origins)},
        [{"label": report["label"], **{key: value for key, value in report.items() if key != "label"}}
         for report in reports],
        ("label", "board_station_mm", "clock", "aperture_xy", "aperture_pixels",
         "aperture_fully_measured", "candidate_origins"),
        np.asarray(image), {}, source_coordinates(source),
        {"assignment": assignment, "board_witness_points": targets},
    )


def board_probe(source, station, clock):
    place = source.placement
    x, y = place.detector(station, clock)
    col, row = int(round(x)), int(round(y))
    if not (0 <= col < place.width and 0 <= row < place.height):
        return {"measured": False, "reason": "outside-frame",
                "source_x": rounded(x, 3), "source_y": rounded(y, 3)}
    return point_read(source, {"x": col, "y": row})
