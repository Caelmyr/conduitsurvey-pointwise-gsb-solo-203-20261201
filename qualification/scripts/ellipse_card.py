#!/usr/bin/env python3
"""GSB-203-14 ConduitSurvey shift qualification card: ellipse compatibility.

Model (from the task statement):
  For a unit edge-normal direction n(theta) = (cos theta, sin theta) in the
  calibrated wall plane (x = detector column = axial, y = detector row =
  clockwise wall, both scales 1 mm/px, no reversal), the 10-90% edge width w
  satisfies
      w(theta)^2 = n^T Q n,   Q = [[a, b], [b, c]]  positive definite.
  The four target normals are theta = 0, 45, 90, 135 degrees, giving
      q0   = a
      q90  = c
      q45  = (a + c + 2b) / 2
      q135 = (a + c - 2b) / 2
  hence the exact ellipse identity q0 + q90 = q45 + q135.

Each reported width w_i is accepted with +/- W_TOL mm, so the true squared
value lies in [(w_i-tol)^2, (w_i+tol)^2].  A band is explainable iff the
linear polytope of (a,b,c) satisfying all four interval constraints is
non-empty and every member is positive definite.  A normal is card-qualified
for a band only if the LINEAR objective n^T Q n is <= T_LIMIT^2 for EVERY
compatible Q (robust LP maximum).
"""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

W_TOL = 0.10
T_LIMIT = 3.10
T2 = T_LIMIT**2
ANGLES = [0.0, 45.0, 90.0, 135.0]

BANDS = {
    "upper_rows_10_55": [2.627, 2.695, 2.627, 2.695],
    "lower_rows_56_85": [2.627, 4.721, 4.776, 2.819],
}

OUT = Path("/workspace/qualification")


def sq_interval(w):
    return ((w - W_TOL) ** 2, (w + W_TOL) ** 2)


def build_constraints(widths):
    """Return (A_ub, b_ub, bounds, meta) for variables x=(a,b,c).

    Inequalities are written A_ub @ x <= b_ub.
    Interval constraints on q0=a, q90=c, q45=(a+c+2b)/2, q135=(a+c-2b)/2
    become pairs of linear inequalities.
    """
    iv = [sq_interval(w) for w in widths]  # order: theta 0, 45, 90, 135
    l0, u0 = iv[0]
    l45, u45 = iv[1]
    l90, u90 = iv[2]
    l135, u135 = iv[3]

    rows, rhs = [], []

    def add(coeffs, bound):
        rows.append(coeffs)
        rhs.append(bound)

    # a in [l0, u0]  -> a <= u0 ; -a <= -l0
    add([1, 0, 0], u0)
    add([-1, 0, 0], -l0)
    # c in [l90, u90]
    add([0, 0, 1], u90)
    add([0, 0, -1], -l90)
    # q45 = 0.5 a + b + 0.5 c in [l45, u45]
    add([0.5, 1.0, 0.5], u45)
    add([-0.5, -1.0, -0.5], -l45)
    # q135 = 0.5 a - b + 0.5 c in [l135, u135]
    add([0.5, -1.0, 0.5], u135)
    add([-0.5, 1.0, -0.5], -l135)

    A_ub = np.asarray(rows, dtype=float)
    b_ub = np.asarray(rhs, dtype=float)
    bounds = [(None, None), (-60.0, 60.0), (None, None)]
    return A_ub, b_ub, bounds, dict(iv=iv, l0=l0, u0=u0, l45=l45, u45=u45,
                                    l90=l90, u90=u90, l135=l135, u135=u135)


def lp_extreme(A_ub, b_ub, bounds, objective, *, maximize=True):
    """Extreme value of a linear objective over the compatible-Q polytope."""
    c = -np.asarray(objective, dtype=float) if maximize else np.asarray(objective, dtype=float)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"LP failed: {res.message}")
    value = -res.fun if maximize else res.fun
    return value, res.x


def q_objective(theta_deg):
    t = np.deg2rad(theta_deg)
    nx, ny = np.cos(t), np.sin(t)
    # n^T Q n = nx^2 a + 2 nx ny b + ny^2 c
    return np.array([nx * nx, 2 * nx * ny, ny * ny]), np.array([nx, ny])


def feasible_point(A_ub, b_ub, bounds):
    res = linprog([0, 0, 0], A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        return None
    return res.x


def pd_margin_bounds(meta):
    """Rigorous crude lower bound on det Q = a c - b^2 over the whole box."""
    a_min, c_min = meta["l0"], meta["l90"]
    b_max = max(abs(meta["u45"] - meta["l135"]), abs(meta["l45"] - meta["u135"])) / 2.0
    det_min = a_min * c_min - b_max**2
    return det_min, b_max


def robust_width_max(A_ub, b_ub, bounds, theta):
    obj, n = q_objective(theta)
    qmax, x = lp_extreme(A_ub, b_ub, bounds, obj, maximize=True)
    return float(np.sqrt(max(qmax, 0.0))), float(qmax), x


def certified_interval(A_ub, b_ub, bounds):
    """Find the angular interval (mod 180) where robust max width <= T_LIMIT.

    Scans 0..180, then bisects the two roots bordering the low-width lobe
    around the minor axis. Returns (lo, hi, roots_detail) with angles in
    degrees in [0, 180).
    """
    grid = np.arange(0.0, 180.0 + 1e-9, 0.25)
    vals = np.array([robust_width_max(A_ub, b_ub, bounds, th)[0] - T_LIMIT for th in grid])
    ok = vals <= 0
    # Find contiguous certified runs on the circle (period 180).
    runs = []
    i = 0
    n = len(grid)
    # handle wrap by duplicating
    ext_ok = np.concatenate([ok, ok[:1]])
    ext_g = np.concatenate([grid, [180.0]])
    j = 0
    while j < n:
        if ext_ok[j]:
            k = j
            while k + 1 < len(ext_ok) and ext_ok[k + 1]:
                k += 1
            runs.append((ext_g[j], ext_g[k]))
            j = k + 1
        else:
            j += 1
    # Merge wrap run (run starting at 0 and run ending at 180) into one
    runs = [r for r in runs if r[1] > r[0]]
    if runs and runs[0][0] == 0.0 and runs[-1][1] == 180.0 and len(runs) > 1:
        first = runs.pop(0)
        last = runs.pop(-1)
        runs.append((last[0], first[1] + 180.0))  # interval expressed across 180
    return runs, grid, vals


def bisect_root(A_ub, b_ub, bounds, a, b):
    fa = robust_width_max(A_ub, b_ub, bounds, a)[0] - T_LIMIT
    fb = robust_width_max(A_ub, b_ub, bounds, b)[0] - T_LIMIT
    for _ in range(80):
        m = 0.5 * (a + b)
        fm = robust_width_max(A_ub, b_ub, bounds, m)[0] - T_LIMIT
        if fa * fm <= 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    return 0.5 * (a + b)


def main():
    report = {"limit_mm": T_LIMIT, "tol_mm": W_TOL, "bands": {}}
    for name, widths in BANDS.items():
        A_ub, b_ub, bounds, meta = build_constraints(widths)
        x0 = feasible_point(A_ub, b_ub, bounds)
        det_min, b_max = pd_margin_bounds(meta)
        band = {
            "readings_mm_in_angle_order": dict(zip(ANGLES, widths)),
            "squared_intervals": {
                f"theta_{int(t)}": [round(sq_interval(w)[0], 6), round(sq_interval(w)[1], 6)]
                for t, w in zip(ANGLES, widths)
            },
            "common_ellipse_exists": x0 is not None,
            "feasible_Q_example": None if x0 is None else {
                "a": round(float(x0[0]), 6), "b": round(float(x0[1]), 6), "c": round(float(x0[2]), 6),
                "det": round(float(x0[0] * x0[2] - x0[1] ** 2), 6),
            },
            "rigorous_min_det_over_box": round(float(det_min), 6),
            "max_abs_b": round(float(b_max), 6),
            "pd_guaranteed_for_all_compatible_Q": bool(det_min > 0),
            "target_normal_robust": {},
        }
        for th, w in zip(ANGLES, widths):
            wmax, qmax, xstar = robust_width_max(A_ub, b_ub, bounds, th)
            band["target_normal_robust"][f"theta_{int(th)}"] = {
                "reported_w_mm": w,
                "own_interval_upper_w_mm": round(w + W_TOL, 4),
                "robust_max_w_mm": round(wmax, 6),
                "robust_max_q": round(qmax, 6),
                "passes_3p10_all_ellipses": bool(wmax <= T_LIMIT + 1e-9),
                "worst_Q": {"a": round(float(xstar[0]), 6), "b": round(float(xstar[1]), 6),
                            "c": round(float(xstar[2]), 6)},
            }
        runs, grid, vals = certified_interval(A_ub, b_ub, bounds)
        band["certified_runs_scan_deg"] = [[round(float(r[0]), 3), round(float(r[1]), 3)] for r in runs]
        # Refine roots for the run that contains theta=0 / 135 lobe.
        refined = []
        for (lo, hi) in runs:
            lo2, hi2 = lo % 180, hi % 180
            # find sign-change brackets on the fine grid around run ends
            def gap_sign(th):
                return robust_width_max(A_ub, b_ub, bounds, th % 180)[0] - T_LIMIT
            # root near lo (outside->inside): scan backwards
            r_lo = bisect_root(A_ub, b_ub, bounds, max(0.0, lo - 1.0), lo) if lo > 0 else None
            r_hi = bisect_root(A_ub, b_ub, bounds, hi, min(179.999, hi + 1.0)) if hi < 180 else None
            refined.append({
                "run_raw": [round(lo, 4), round(hi, 4)],
                "root_low_deg": round(r_lo, 4) if r_lo is not None else 0.0,
                "root_high_deg": round(r_hi, 4) if r_hi is not None else 180.0,
            })
        band["certified_interval_refined"] = refined
        # Robust envelope at convenient directions for the card/review.
        probe_angles = [0, 11.25, 22.5, 33.75, 45, 56.25, 67.5, 90, 112.5, 135, 157.5, 168.75]
        band["robust_width_grid_mm"] = {
            str(th): round(robust_width_max(A_ub, b_ub, bounds, th)[0], 4) for th in probe_angles
        }
        report["bands"][name] = band
        print(f"== {name} ==")
        print(json.dumps(band, ensure_ascii=False, indent=2))
    # Card-level intersection over the two bands for window rows 10-85.
    print("\n== CARD DECISION SUMMARY ==")
    for name, band in report["bands"].items():
        print(name, "common ellipse:", band["common_ellipse_exists"],
              "| PD all:", band["pd_guaranteed_for_all_compatible_Q"],
              "| intervals:", band["certified_interval_refined"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ellipse_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nwrote", OUT / "ellipse_report.json")


if __name__ == "__main__":
    main()
