"""Image quality screening for optical orthophotos and on-site camera checks."""

from itertools import product

import numpy as np
from scipy import ndimage

from .colour import robust_location, luminance_from_frame
from .statistics import metres_sq, summaries
from .spatial import read_polygon
from .values import InputError, integer, rounded, value_range


def item_statistics(values, min_count):
    if len(values) < min_count:
        return {"valid": False, "median": None, "noise": None, "measured_range": None}
    centre, noise = robust_location(values)
    low, high = np.percentile(values, (5, 95))
    return {"valid": True, "median": rounded(centre), "noise": rounded(noise), "measured_range": rounded(high - low)}


def uniform_blocks(shape, width):
    row_edges = list(range(0, shape[0], width)) + [shape[0]]
    column_edges = list(range(0, shape[1], width)) + [shape[1]]
    for (top, bottom), (left, right) in product(zip(row_edges[:-1], row_edges[1:]), zip(column_edges[:-1], column_edges[1:])):
        yield slice(top, bottom), slice(left, right)


def flatness_grid(frame, params):
    vertices, selected = read_polygon(params.get("points"), frame.shape)
    thermal, valid = luminance_from_frame(frame)
    samples = thermal[selected & valid]
    if len(samples) < 10:
        raise InputError("Choose a check target with at least ten measured pixels.")
    width = integer(params.get("cell_px", 24), "Grid cell size (pixels)", 8, 100)
    limit_c = value_range(params.get("maximum_deviation", .09), "Allowed difference from field median", .002, 1)
    min_support = value_range(params.get("coverage", 0.75), "Grid cell minimum coverage", 0.05, 1)
    median, dispersion = robust_location(samples)
    report = []
    highlights = np.zeros(frame.shape, dtype=bool)
    checked = np.zeros(frame.shape, dtype=bool)
    deviations = np.full(frame.shape, np.nan, dtype=float)
    for row, col in uniform_blocks(frame.shape, width):
        measured = selected[row, col] & valid[row, col]
        count = int(selected[row, col].sum())
        if count == 0:
            continue
        values = thermal[row, col][measured]
        coverage = len(values) / count
        qualified = coverage >= min_support and len(values) >= 4
        stat = item_statistics(values, 4)
        difference = stat["median"] - median if qualified else np.nan
        fails = qualified and abs(difference) > limit_c
        if qualified:
            checked[row, col] = measured
            deviations[row, col][measured] = thermal[row, col][measured] - median
        if fails:
            highlights[row, col] = measured
        report.append(
            {
                "box": [col.start, row.start, col.stop, row.stop], "measured": len(values), "requested": count,
                "coverage": round(coverage, 4), "median": stat["median"], "difference": rounded(difference),
                "scatter": stat["noise"], "decision": "uneven" if fails else "comparable" if qualified else "need retake",
            }
        )
    top = sorted(report, key=lambda item: (item["difference"] is not None, abs(item["difference"] or 0)), reverse=True)
    return {
        "title": "Flat target consistency",
        "annotation": vertices.tolist(),
        "statistics": {
            "field_median": rounded(median), "field_mad": rounded(dispersion),
            "checked_pixels": int(checked.sum()), "uneven_pixels": int(highlights.sum()),
            "unusable_cells": sum(item["decision"] == "need retake" for item in report),
        },
        "cells": top[:120],
        "legend": "A flat target test assumes the target is physically uniform during the survey.",
    }, {"main": deviations, "support": checked, "uncertain": highlights}


def _normalised_variance(data, support, window):
    weighted = np.where(support, data, 0)
    mean = ndimage.uniform_filter(weighted, size=window, mode="constant")
    square = ndimage.uniform_filter(weighted ** 2, size=window, mode="constant")
    keep = ndimage.uniform_filter(support.astype(float), size=window, mode="constant")
    average = np.divide(mean, keep, out=np.zeros_like(mean), where=keep > 0.01)
    energy = np.divide(square, keep, out=np.zeros_like(square), where=keep > 0.01)
    variance = np.maximum(0, energy - average ** 2)
    return np.sqrt(variance), keep


def _laplacian_magnitude(lights, support):
    stencil = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)
    fully_sampled = ndimage.convolve(support.astype(int), stencil, mode="constant") == 5
    laplace_stencil = stencil.copy()
    laplace_stencil[1, 1] = -4
    laplace = ndimage.convolve(np.where(support, lights, 0), laplace_stencil, mode="nearest")
    return np.abs(laplace), fully_sampled


def focus_grid(frame, params):
    vertices, selected = read_polygon(params.get("points"), frame.shape)
    detail_min = value_range(params.get("minimum_structure", .025), "Minimum detail contrast", .002, 1)
    width = integer(params.get("cell_px", 32), "Focus tile size", 12, 120)
    limit = value_range(params.get("minimum_ratio", 0.09), "Minimum relative sharpness", 0.01, 0.8)
    light, valid = luminance_from_frame(frame)
    local_spread, filled = _normalised_variance(light, valid, 5)
    curvature, fully_sampled = _laplacian_magnitude(light, valid)
    measured = valid & selected & (filled > 0.92) & fully_sampled
    informative = measured & (local_spread >= detail_min)
    output = np.full(frame.shape, np.nan)
    np.divide(curvature, local_spread, out=output, where=informative)
    low = np.zeros(frame.shape, dtype=bool)
    rows = []
    for ys, xs in uniform_blocks(frame.shape, width):
        in_tile = informative[ys, xs]
        seen = int(in_tile.sum())
        if not np.any(selected[ys, xs]):
            continue
        sample = output[ys, xs][in_tile]
        score = np.percentile(sample, 60) if seen >= 6 else np.nan
        flagged = bool(np.isfinite(score) and score < limit)
        if flagged:
            low[ys, xs] = in_tile
        rows.append(
            {"window": [xs.start, ys.start, xs.stop, ys.stop], "pixels_with_detail": seen,
             "relative_sharpness": rounded(score), "likely_soft": flagged, "has_measurable_detail": seen >= 6}
        )
    return {
        "title": "Optical focus field",
        "annotation": vertices.tolist(),
        "statistics": {
            "supported_pixels": int(measured.sum()), "informative_pixels": int(informative.sum()),
            "soft_patches": sum(item["likely_soft"] for item in rows),
            "uniform_patches": sum(not item["has_measurable_detail"] for item in rows),
        },
        "windows": rows[:120],
        "legend": "A low-texture scene cannot provide a focus check, even if it looks soft.",
    }, {"main": output, "support": informative, "uncertain": low}
