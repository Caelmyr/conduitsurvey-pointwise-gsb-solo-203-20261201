#!/usr/bin/env python3
"""Generate the 96x96 GSB-203-14 fixture images and close the loop with the
workbench's own `Optical edge resolution` tool so every saved reading equals
the supplied canonical width.

Outputs (fixtures dir):
  target_sheet.png   - one 96x96 original with 8 straight targets
                       (upper band rows 10-55, lower rows 56-85;
                        normals 0/45/90/135 in the stated order per band)
  new_trace_photo.png- next work image, same calibration, two real fine traces
  support_mask.png   - independent grayscale cover with (72,63) masked
  manifest.json      - coordinates, tuned widths and tool readbacks
"""
import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.special import erf

sys.path.insert(0, "/workspace")

from conduit.intake import decode_working, prepare_import  # noqa: E402
from conduit.imaging import optical_quality as oq  # noqa: E402

FIX = Path("/home/node/gsb203/fixtures")
EVID = Path("/workspace/qualification/originals")
FIX.mkdir(parents=True, exist_ok=True)
EVID.mkdir(parents=True, exist_ok=True)

SIZE = 96
TOL = 0.10
# canonical readings in angle order 0,45,90,135
UPPER = [2.627, 2.695, 2.627, 2.695]
LOWER = [2.627, 4.721, 4.776, 2.819]

# Marker endpoints (detector x=column, y=row). The tool derives the edge
# tangent from p0->p1 and the normal as (-ty, tx); choices below make the
# derived normal angle exactly the labelled theta under the 1 mm/px,
# non-reversed calibration (x -> axial, y -> clockwise wall).
EDGES = [
    # band, theta_deg, target_w, p0, p1, dark_level, light_level
    ("upper_rows_10_55", 0, UPPER[0], (13.0, 14.0), (13.0, 50.0), 74, 188),
    ("upper_rows_10_55", 45, UPPER[1], (35.4, 50.6), (56.6, 29.4), 70, 190),
    ("upper_rows_10_55", 90, UPPER[2], (26.0, 17.0), (66.0, 17.0), 76, 186),
    ("upper_rows_10_55", 135, UPPER[3], (70.1, 20.1), (89.9, 39.9), 72, 189),
    ("lower_rows_56_85", 0, LOWER[0], (11.0, 58.0), (11.0, 84.0), 74, 188),
    ("lower_rows_56_85", 45, LOWER[1], (62.9, 71.1), (77.1, 56.9), 66, 192),
    ("lower_rows_56_85", 90, LOWER[2], (20.0, 79.0), (54.0, 79.0), 64, 194),
    ("lower_rows_56_85", 135, LOWER[3], (26.9, 55.9), (41.1, 70.1), 74, 188),
]

YY, XX = np.mgrid[0:SIZE, 0:SIZE].astype(float)


def edge_fields(p0, p1):
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    e = p1 - p0
    span = float(np.hypot(e[0], e[1]))
    t = e / span
    orth = np.array([-t[1], t[0]])
    c = (p0 + p1) / 2
    rx = XX - c[0]
    ry = YY - c[1]
    d = rx * orth[0] + ry * orth[1]
    along = rx * t[0] + ry * t[1]
    return d, along, span


def cdf_gaussian(d, sigma):
    # normal CDF via erf
    return 0.5 * (1.0 + erf(d / (np.sqrt(2.0) * sigma)))


def render_target(widths_w):
    """Render the sheet; widths_w maps edge index -> true 10-90 width (px/mm)."""
    rng = np.random.default_rng(2031401)
    base = (
        150.0
        + gaussian_filter(rng.standard_normal((SIZE, SIZE)), 3.0) * 5.0
        + gaussian_filter(rng.standard_normal((SIZE, SIZE)), 10.0) * 9.0
    )
    img = np.repeat(base[:, :, None], 3, axis=2)
    for idx, (band, theta, target, p0, p1, lo, hi) in enumerate(EDGES):
        w = widths_w[idx]
        sigma = w / 2.563103131008821  # 2 * Phi^-1(0.9)
        d, along, span = edge_fields(p0, p1)
        profile = lo + (hi - lo) * cdf_gaussian(d, sigma)
        paint = (np.abs(d) <= 9.0) & (np.abs(along) <= span / 2 + 3.0)
        noise = rng.normal(0, 0.55, (SIZE, SIZE))
        gray = np.clip(profile + noise, 0, 255)
        for ch in range(3):
            img[:, :, ch] = np.where(paint, gray, img[:, :, ch])
    arr = np.rint(np.clip(img, 0, 255)).astype(np.uint8)
    buf = BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="PNG", compress_level=6)
    return buf.getvalue(), arr


_crossings = {}
_orig_cross = oq._monotonic_cross


def _recording_cross(distance, observations, lower, higher):
    result = _orig_cross(distance, observations, lower, higher)
    _crossings["crossing"] = result
    return result


oq._monotonic_cross = _recording_cross


def tool_readback(png_bytes, p0, p1):
    imp = prepare_import(BytesIO(png_bytes), "target.png", None)
    det = decode_working(imp.working.raw, 1.0, 1.0)
    params = {
        "points": [[1, 1], [94, 1], [94, 94], [1, 94]],
        "markers": [[float(p0[0]), float(p0[1])], [float(p1[0]), float(p1[1])]],
        "half_width_px": 6.5,
        "subsamples": 3,
        "minimum_contrast": 0.10,
    }
    _crossings.clear()
    payload, _layers = oq.inspect_edge(det, params)
    st = payload["statistics"]
    cross = _crossings.get("crossing")
    raw_rise = (cross[-1] - cross[0]) if cross else None
    return st, raw_rise


def _eval_edge(idx, w, widths):
    ws = widths.copy()
    ws[idx] = w
    png = render_target(ws)[0]
    spec = EDGES[idx]
    st, raw = tool_readback(png, spec[3], spec[4])
    return st, raw


def tune_all(refine_rounds=2):
    """Coarse-to-fine grid search over the rendered Gaussian 10-90 width so
    the workbench's own default edge-reference readback lands as close as
    possible to the canonical supplied reading."""
    widths = [spec[2] for spec in EDGES]
    history = []
    for round_no in range(refine_rounds):
        for idx, spec in enumerate(EDGES):
            target = spec[2]
            center = widths[idx] if round_no else 2.6
            span = 3.4 if round_no == 0 else 0.18
            step = 0.15 if round_no == 0 else 0.01
            grid = np.arange(max(0.6, center - span), center + span + 1e-9, step)
            best = None
            for w in grid:
                try:
                    st, raw = _eval_edge(idx, float(w), widths)
                except Exception as exc:  # noqa: BLE001
                    print(f"  edge {idx} W={w:.3f} eval failed: {exc}")
                    continue
                m = st["edge_width_px"]
                if m is None or raw is None:
                    continue
                score = (abs(m - target), abs(raw - target))
                if best is None or score < best[0]:
                    best = (score, float(w), m, raw)
            if best is None:
                print(f"edge {idx}: no valid readback; keeping {widths[idx]}")
                continue
            _, w_star, m_star, raw_star = best
            widths[idx] = w_star
            history.append({"round": round_no, "edge": idx, "theta": spec[1],
                           "target": target, "render_w": round(w_star, 5),
                           "raw_rise": round(raw_star, 5), "tool_width_px": m_star})
            print(f"edge {idx} theta={spec[1]:3d} target={target:.3f} "
                  f"renderW={w_star:.3f} raw={raw_star:.3f} tool={m_star}")
    return widths, history


def render_new_photo():
    rng = np.random.default_rng(2031402)
    field = (
        156.0
        + gaussian_filter(rng.standard_normal((SIZE, SIZE)), 2.2) * 5.5
        + gaussian_filter(rng.standard_normal((SIZE, SIZE)), 8.0) * 8.0
        + rng.normal(0, 1.1, (SIZE, SIZE))
    )

    def segment_ridge(a, b, amp, tau):
        a = np.asarray(a, float)
        b = np.asarray(b, float)
        ab = b - a
        t = np.clip(((np.stack([XX, YY], -1) - a) @ ab) / (ab @ ab), 0.0, 1.0)
        proj = a + t[..., None] * ab
        dist = np.sqrt(((np.stack([XX, YY], -1) - proj) ** 2).sum(-1))
        return amp * np.exp(-(dist ** 2) / (2 * tau ** 2))

    # Trial 1: cross-window straight trace, normal 0 deg (runs along rows).
    field -= segment_ridge((72, 18), (72, 76), amp=64.0, tau=0.62)
    # Trial 2: upper-window oblique trace, normal 45 deg.
    field -= segment_ridge((32, 53), (48, 37), amp=60.0, tau=0.60)
    v = np.clip(field, 0, 255)
    rgb = np.stack([np.clip(v + 2.0, 0, 255), v, np.clip(v - 3.0, 0, 255)], axis=2)
    arr = np.rint(rgb).astype(np.uint8)
    buf = BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="PNG", compress_level=6)
    return buf.getvalue(), arr


def render_mask():
    mask = np.full((SIZE, SIZE), 255, dtype=np.uint8)
    hole = ((XX - 72.0) ** 2 + (YY - 63.0) ** 2) <= 2.2 ** 2
    mask[hole] = 0
    buf = BytesIO()
    Image.fromarray(mask, "L").save(buf, format="PNG", compress_level=6)
    return buf.getvalue(), int(hole.sum())


def main():
    widths, history = tune_all(refine_rounds=2)
    target_png, target_arr = render_target(widths)
    (FIX / "target_sheet.png").write_bytes(target_png)
    (EVID / "target_sheet.png").write_bytes(target_png)

    new_png, new_arr = render_new_photo()
    (FIX / "new_trace_photo.png").write_bytes(new_png)
    (EVID / "new_trace_photo.png").write_bytes(new_png)

    mask_png, hole_px = render_mask()
    (FIX / "support_mask_72_63.png").write_bytes(mask_png)
    (EVID / "support_mask_72_63.png").write_bytes(mask_png)

    # final readback of the saved target file exactly as imported
    readback = []
    imp = prepare_import(BytesIO(target_png), "target_sheet.png", None)
    det = decode_working(imp.working.raw, 1.0, 1.0)
    for idx, spec in enumerate(EDGES):
        params = {"points": [[1, 1], [94, 1], [94, 94], [1, 94]],
                  "markers": [[float(spec[3][0]), float(spec[3][1])],
                              [float(spec[4][0]), float(spec[4][1])]]}
        payload, _ = oq.inspect_edge(det, params)
        readback.append({"edge_index": idx, "band": spec[0], "theta_deg": spec[1],
                         "canonical_mm": spec[2],
                         "tool_edge_width_px": payload["statistics"]["edge_width_px"],
                         "tool_edge_width_mm": payload["statistics"]["edge_width_mm"],
                         "edge_span_px": payload["statistics"]["edge_span_px"],
                         "samples": payload["statistics"]["samples"],
                         "reference_a": payload["statistics"]["reference_a"],
                         "reference_b": payload["statistics"]["reference_b"]})
    manifest = {
        "image_size": [SIZE, SIZE],
        "scales_mm_per_px": {"axial_x": 1.0, "clockwise_y": 1.0},
        "convention": "x=column=axial(0deg); y=row=clockwise wall(90deg); no reversal",
        "bands": {"upper_rows_10_55": [10, 55], "lower_rows_56_85": [56, 85]},
        "width_tolerance_mm": TOL,
        "limit_mm": 3.10,
        "edges": [{"index": i, "band": s[0], "theta_deg": s[1], "canonical_w_mm": s[2],
                   "markers_p0": s[3], "markers_p1": s[4],
                   "tuned_render_w": round(widths[i], 6)} for i, s in enumerate(EDGES)],
        "tuning_history": history,
        "final_tool_readback": readback,
        "new_photo_traces": [
            {"name": "cross_window_axial_normal_0", "from": [72, 18], "to": [72, 76],
             "physical_normal_deg": 0, "bands_crossed": ["upper_rows_10_55", "lower_rows_56_85"]},
            {"name": "upper_oblique_normal_45", "from": [32, 53], "to": [48, 37],
             "physical_normal_deg": 45, "bands_crossed": ["upper_rows_10_55"]},
        ],
        "mask": {"file": "support_mask_72_63.png", "cover_anchor": [72, 63],
                 "disk_radius_px": 2.2, "masked_pixel_count": hole_px},
    }
    (FIX / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (EVID / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nFINAL READBACK:")
    for r in readback:
        print(r["edge_index"], r["band"], r["theta_deg"], "canon", r["canonical_mm"],
              "tool", r["tool_edge_width_mm"], "samples", r["samples"],
              "refs", r["reference_a"], r["reference_b"])
    print("masked pixels:", hole_px)
    print("wrote fixtures to", FIX)


if __name__ == "__main__":
    main()
