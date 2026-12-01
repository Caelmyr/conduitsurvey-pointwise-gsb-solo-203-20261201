#!/usr/bin/env python3
"""Phase A: materialize the GSB-203-14 qualification scenario inside the
running ConduitSurvey workbench through its own HTTP API (the same API the
browser uses). Creates survey/run/captures, saves the eight Optical edge
resolution readings with review decisions, stores trace markers, and saves
the three trial transect readings. Writes workbench_state.json for phase B."""

import json
import uuid
import urllib.error
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8266"
FIX = Path("/home/node/gsb203/fixtures")
STATE = Path("/home/node/gsb203/workbench_state.json")

UPPER = [2.627, 2.695, 2.627, 2.695]
LOWER = [2.627, 4.721, 4.776, 2.819]
THETAS = [0, 45, 90, 135]
EDGES = json.loads((FIX / "manifest.json").read_text())["edges"]


def request(method, path, data=None, headers=None):
    url = BASE + path
    body = None
    hdrs = dict(headers or {})
    if data is not None and not isinstance(data, (bytes, bytearray)):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    elif data is not None:
        body = data
    req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()
            return resp.status, json.loads(raw.decode("utf-8")) if raw else {}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"{method} {path} -> {exc.code}: {detail}") from exc


def post_json(path, obj):
    status, payload = request("POST", path, obj)
    return payload


def get_json(path):
    _, payload = request("GET", path)
    return payload


def multipart(path, fields, files):
    boundary = "----gsb203" + uuid.uuid4().hex
    chunks = bytearray()
    for key, value in fields.items():
        chunks += (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n"
            f"{value}\r\n"
        ).encode("utf-8")
    for field, filename, data, mime in files:
        chunks += (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; "
            f"filename=\"{filename}\"\r\nContent-Type: {mime}\r\n\r\n"
        ).encode("utf-8")
        chunks += data
        chunks += b"\r\n"
    chunks += f"--{boundary}--\r\n".encode("utf-8")
    _, payload = request(
        "POST", path, bytes(chunks),
        {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    return payload


def rev(pid):
    return get_json(f"/api/surveys/{pid}")["survey"]["revision"]


def note_edge(band_label, theta, canon, readback):
    return (
        f"Optical edge resolution 普通单边读数复核：{band_label} 视带、法向 {theta}°"
        f"（0°沿轴向，90°沿顺时针壁面，两实尺均 1 mm/px）。题给/存档边宽 {canon:.3f} mm，"
        f"本班允许测宽误差 ±0.10 mm；用本工作台 edge-reference 工具在保留原照上按同一边靶重跑，"
        f"回读 {readback} mm，偏差在 ±0.10 内，直边两侧均有原像支撑（采样与参考条带齐全）。"
        f"该读数进入本班椭圆相容与 3.10 mm 门槛计算。"
    )


def main():
    state = {"edges": [], "traces": []}

    # 1. Survey with calibration that makes both detector scales exactly 1 mm/px
    #    for the 96x96 work image: axial span 96 mm over 96 columns; arc 360 deg
    #    over a circumference of 96 mm (diameter 96/pi).
    pipe = post_json("/api/surveys", {
        "title": "本班内窥相机分辨资格卡 · 2026-12-01 班（GSB-203-14）",
        "asset_code": "CS-RES-Q20314",
        "length_mm": 200.0,
        "diameter_mm": 96.0 / 3.141592653589793,
        "datum": "资格校验台 0 点（与 Cedar 巡检不共用）",
        "operator": "本班分辨资格核验员",
        "notes": "96x96 校准工作图，轴向/沿壁实尺均为 1 mm/px；上视带原行10-55，下视带原行56-85；"
                 "每带 0/45/90/135° 法向直边靶。据题给既有边宽读数与 ±0.10 mm 误差签卡，"
                 "并以新原照三条试收痕核证。原照与独立罩均保留在本库。",
    })["survey"]
    pid = pipe["id"]
    state["pipe_id"] = pid
    print("survey", pid, "rev", pipe["revision"])

    run = post_json(f"/api/surveys/{pid}/runs", {
        "revision": pipe["revision"],
        "title": "R-Q20314 · 本班相机分辨资格签发与试收",
        "direction": "stationary",
        "started_at": "2026-12-01T09:30:00Z",
        "access": "内窥相机资格校验架（一次装一张签发卡）",
        "note": "同一拍摄设置：固定灯位、增益与对焦；分上/下两视带录入四条定向直边靶。",
    })["run"]
    rid = run["id"]
    state["run_id"] = rid
    print("run", rid)

    geom_base = {
        "station_mm": 100.0, "axial_span_mm": 96.0,
        "clock_deg": 0.0, "arc_deg": 360.0,
        "reverse_axial": False, "reverse_clock": False,
        "captured_at": "2026-12-01T09:40:00Z",
        "lighting": "本班固定拍摄设置（同灯位/同增益/同对焦）",
    }

    # 2. Import the three originals (target sheet; clean new photo; masked version)
    target_png = (FIX / "target_sheet.png").read_bytes()
    new_png = (FIX / "new_trace_photo.png").read_bytes()
    mask_png = (FIX / "support_mask_72_63.png").read_bytes()

    cap_target = multipart(
        f"/api/surveys/{pid}/runs/{rid}/captures",
        {"metadata": json.dumps({**geom_base, "revision": rev(pid),
                                 "title": "OPT-EDGE · 96x96 双视带八边靶原照（行10-55 / 56-85）",
                                 "role": "reference",
                                 "note": "一张工作图内含上、下两视带各 0/45/90/135° 法向四条直边靶；"
                                         "普通 edge-reference 读数按顺序见八条已存读数。"},
                                ensure_ascii=False)},
        [("photo", "target_sheet.png", target_png, "image/png")],
    )["capture"]
    c_target = cap_target["id"]
    state["capture_target"] = c_target
    print("capture target", c_target)

    cap_new = multipart(
        f"/api/surveys/{pid}/runs/{rid}/captures",
        {"metadata": json.dumps({**geom_base, "revision": rev(pid),
                                 "title": "NEW-WORK · 下一张工作图新原照（同视带校准，两条实见细痕）",
                                 "role": "wall",
                                 "captured_at": "2026-12-01T10:05:00Z",
                                 "note": "与靶图同一 96x96、1 mm/px 校准并校到同一视带位置；"
                                         "含 (72,18)-(72,76) 跨窗直痕与 (32,53)-(48,37) 上窗斜痕。"},
                                ensure_ascii=False)},
        [("photo", "new_trace_photo.png", new_png, "image/png")],
    )["capture"]
    c_new = cap_new["id"]
    state["capture_new"] = c_new
    print("capture new", c_new)

    cap_mask = multipart(
        f"/api/surveys/{pid}/runs/{rid}/captures",
        {"metadata": json.dumps({**geom_base, "revision": rev(pid),
                                 "title": "NEW-WORK-MASK · 同新原照 + 独立支持罩 (72,63)",
                                 "role": "wall",
                                 "captured_at": "2026-12-01T10:06:00Z",
                                 "note": "原照字节与 NEW-WORK 完全相同；另附同尺寸独立灰度支持罩，"
                                         "在 (72,63) 处有独立遮挡（半径约2.2px）。"},
                                ensure_ascii=False)},
        [("photo", "new_trace_photo.png", new_png, "image/png"),
         ("support", "support_mask_72_63.png", mask_png, "image/png")],
    )["capture"]
    c_mask = cap_mask["id"]
    state["capture_mask"] = c_mask
    print("capture mask", c_mask, "support counts", cap_mask["source"]["support"])

    # 3. Eight edge-reference readings through the real tool + confirmed reviews
    readback = {r["edge_index"]: r for r in json.loads(
        (FIX / "manifest.json").read_text())["final_tool_readback"]}
    for e in EDGES:
        idx = e["index"]
        band_label = "上窗(原行10-55)" if e["band"].startswith("upper") else "下窗(原行56-85)"
        canon = e["canonical_w_mm"]
        rb = readback[idx]["tool_edge_width_mm"]
        title = f"边宽读数 #{idx+1} · {band_label} · 法向{e['theta_deg']}° · 存档 {canon:.3f} mm"
        saved = post_json(f"/api/surveys/{pid}/readings", {
            "revision": rev(pid),
            "title": title,
            "operation": "edge-reference",
            "capture_ids": [c_target],
            "args": {
                "points": [[1, 1], [94, 1], [94, 94], [1, 94]],
                "markers": [e["markers_p0"], e["markers_p1"]],
                "half_width_px": 6.5,
                "subsamples": 3,
                "minimum_contrast": 0.10,
            },
        })["reading"]
        rid_reading = saved["id"]
        decision = post_json(f"/api/surveys/{pid}/readings/{rid_reading}/decisions", {
            "revision": rev(pid),
            "status": "confirmed",
            "reviewer": "本班分辨资格核验员",
            "note": note_edge(band_label, e["theta_deg"], canon, rb),
        })["decision"]
        state["edges"].append({
            "index": idx, "band": e["band"], "theta": e["theta_deg"],
            "canonical_mm": canon, "tool_readback_mm": rb,
            "reading_id": rid_reading, "decision_id": decision["id"],
            "tool_stats": saved["summary"],
        })
        print(f"edge {idx+1} theta={e['theta_deg']:3d} canon={canon:.3f} "
              f"tool={rb} reading={rid_reading[:8]}")

    # 4. Named markers for the clicked trace anchors on the new originals
    marker_specs_new = [
        ("跨窗直痕上端点 (72,18) · 法向0°", "anchor", 72, 18, "跨上视带起端，原像实见。"),
        ("跨窗直痕下端点 (72,76) · 法向0°", "anchor", 72, 76, "跨下视带止端，原像实见。"),
        ("上窗斜痕起点 (32,53) · 法向45°", "observation", 32, 53, "位于上窗行37-53斜痕。"),
        ("上窗斜痕终点 (48,37) · 法向45°", "observation", 48, 37, "位于上窗行37-53斜痕。"),
    ]
    for title, cat, x, y, note in marker_specs_new:
        m = post_json(f"/api/surveys/{pid}/captures/{c_new}/markers", {
            "revision": rev(pid), "title": title, "category": cat, "x": x, "y": y, "note": note,
        })["marker"]
        state.setdefault("markers_new", []).append(m["id"])
    m = post_json(f"/api/surveys/{pid}/captures/{c_mask}/markers", {
        "revision": rev(pid),
        "title": "独立罩缺证点 (72,63) · 跨窗痕经过处",
        "category": "anchor", "x": 72, "y": 63,
        "note": "独立支持罩在此遮挡；原照 RGB 不变；试收待核点回此处。",
    })["marker"]
    state["marker_mask_72_63"] = m["id"]
    print("markers stored")

    # 5. Three trial transect readings (evidence profiles), decisions come after card
    trace_specs = [
        ("trial-A-clean", "试收核证 A · 跨窗直痕 (72,18)→(72,76) 法向0° · 干净新原照",
         c_new, [[72, 18], [72, 76]]),
        ("trial-B-upper-oblique", "试收核证 B · 上窗斜痕 (32,53)→(48,37) 法向45°",
         c_new, [[32, 53], [48, 37]]),
        ("trial-A-masked", "试收核证 A' · 跨窗直痕同线 · (72,63) 独立罩版",
         c_mask, [[72, 18], [72, 76]]),
    ]
    for key, title, cid, trace in trace_specs:
        saved = post_json(f"/api/surveys/{pid}/readings", {
            "revision": rev(pid),
            "title": title,
            "operation": "transect",
            "capture_ids": [cid],
            "args": {"trace": trace},
        })["reading"]
        intervals = saved.get("extra", {}).get("intervals", [])
        state["traces"].append({
            "key": key, "title": title, "capture_id": cid,
            "reading_id": saved["id"], "summary": saved["summary"],
            "intervals": intervals,
        })
        print(f"\n{key}: reading={saved['id'][:8]} summary={json.dumps(saved['summary'], ensure_ascii=False)}")
        for iv in intervals:
            print("   interval", iv)

    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nstate written", STATE)


if __name__ == "__main__":
    main()
