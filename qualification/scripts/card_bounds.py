#!/usr/bin/env python3
"""Exact angular boundaries and conservative signed normal set for the card."""
import json
import sys
from pathlib import Path

from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ellipse_card as ec

out = {}
for name, widths in ec.BANDS.items():
    A, b, bounds, meta = ec.build_constraints(widths)

    def excess(theta):
        return ec.robust_width_max(A, b, bounds, theta)[0] - ec.T_LIMIT

    # dense scan to locate sign changes over [0, 180)
    grid = [i * 0.1 for i in range(1800)]
    signs = [(t, excess(t)) for t in grid]
    changes = []
    for (t0, e0), (t1, e1) in zip(signs, signs[1:]):
        if e0 == 0 or e0 * e1 < 0:
            r = brentq(excess, t0, t1, xtol=1e-10)
            changes.append(round(r, 6))
    # wrap boundary at 0/180: check excess(0)
    out[name] = {
        "sign_changing_roots_deg": changes,
        "excess_at_0": round(excess(0.0), 6),
        "excess_at_180": round(excess(180.0), 6),
    }
    # integer-degree boundary probes for the lower lobe (only meaningful lower)
    probes = {}
    for th in list(range(0, 12)) + list(range(128, 181)):
        wmax, qmax, _ = ec.robust_width_max(A, b, bounds, float(th))
        probes[th] = round(wmax, 4)
    out[name]["integer_probe_width_mm"] = probes

print(json.dumps(out, ensure_ascii=False, indent=1))
Path("/workspace/qualification/card_bounds.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

# Explicit card set verification: conservative integer-degree wrap interval
# [132,180] U [0,7] for the LOWER band (the intersection over both bands).
A, b, bounds, meta = ec.build_constraints(ec.BANDS["lower_rows_56_85"])
print("\n-- conservative signed N_card checks (lower band worst case) --")
for th in [132, 133, 134, 135, 179, 0, 1, 6, 7, 8]:
    wmax, _, _ = ec.robust_width_max(A, b, bounds, float(th))
    print(f"theta={th:3d}  robust_max_w={wmax:.4f}  pass={wmax <= ec.T_LIMIT}")

# Upper band at the oblique trial normal 45 and at any direction max envelope
Au, bu, bdsu, _ = ec.build_constraints(ec.BANDS["upper_rows_10_55"])
worst_over_angles = max(ec.robust_width_max(Au, bu, bdsu, float(t))[0]
                        for t in [i * 0.5 for i in range(360)])
print("\nupper band global robust worst width over all normals:", round(worst_over_angles, 4))
for th in (0, 45):
    wm, _, _ = ec.robust_width_max(Au, bu, bdsu, float(th))
    wl, _, _ = ec.robust_width_max(A, b, bounds, float(th))
    print(f"theta={th}: upper robust {wm:.4f} | lower robust {wl:.4f} | limit {ec.T_LIMIT}")
