#!/usr/bin/env python3
"""Phase B: build the signed qualification card artifacts, persist the card as
a ConduitSurvey saved reading with its JSON/Markdown attachments (using the
workbench Library on the same data dir the server uses), record the card
signature decision and the three trial review decisions through the HTTP API,
and issue the card evidence ZIP."""

import json
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/home/node/gsb203/scripts")

from conduit.geometry import Placement  # noqa: E402
from conduit.imaging.values import now_iso  # noqa: E402
from conduit.intake import Asset  # noqa: E402
from conduit.store import Library  # noqa: E402

BASE = "http://127.0.0.1:8266"
DATA = "/workspace/runtime-data"
QUAL = Path("/workspace/qualification")
STATE_PATH = Path("/home/node/gsb203/workbench_state.json")
CARD_ID = "CS-RES-CARD-20314-01"
REVIEWER = "本班分辨资格核验员"


def http(method, path, obj=None):
    data = None
    headers = {}
    if obj is not None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()
            return json.loads(raw.decode("utf-8")) if raw else {}
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{method} {path} -> {exc.code}: {exc.read().decode('utf-8','replace')}") from exc


def current_rev(pid):
    return http("GET", f"/api/surveys/{pid}")["survey"]["revision"]


def build_card(state, report):
    up = report["bands"]["upper_rows_10_55"]
    lo = report["bands"]["lower_rows_56_85"]
    lower_roots = json.loads((QUAL / "card_bounds.json").read_text())[
        "lower_rows_56_85"]["sign_changing_roots_deg"]
    root_pos, root_neg = sorted(lower_roots)  # ~7.066, ~131.558

    def robust(band, theta):
        return band["target_normal_robust"][f"theta_{theta}"]["robust_max_w_mm"]

    edge_rows = []
    for e in state["edges"]:
        th = e["theta"]
        key = f"theta_{th}"
        edge_rows.append({
            "band": "upper_rows_10_55" if e["band"].startswith("upper") else "lower_rows_56_85",
            "theta_deg": th,
            "canonical_w_mm": e["canonical_mm"],
            "interval_w_mm": [round(e["canonical_mm"] - 0.10, 3), round(e["canonical_mm"] + 0.10, 3)],
            "tool_replay_w_mm": e["tool_readback_mm"],
            "robust_max_w_upper_mm": up["target_normal_robust"][key]["robust_max_w_mm"],
            "robust_max_w_lower_mm": lo["target_normal_robust"][key]["robust_max_w_mm"],
            "pass_3p10_upper": up["target_normal_robust"][key]["passes_3p10_all_ellipses"],
            "pass_3p10_lower": lo["target_normal_robust"][key]["passes_3p10_all_ellipses"],
            "reading_id": e["reading_id"],
        })

    trace_by_key = {t["key"]: t for t in state["traces"]}
    trial_reviews = [
        {
            "case": "trial-A-clean",
            "trace": {"from": [72, 18], "to": [72, 76]},
            "physical_normal_deg": 0,
            "bands_traversed": ["upper_rows_10_55", "lower_rows_56_85"],
            "capture_id": state["capture_new"],
            "transect": {"length_mm": trace_by_key["trial-A-clean"]["summary"]["length_mm"],
                         "measured_positions": trace_by_key["trial-A-clean"]["summary"]["measured_positions"],
                         "total_positions": trace_by_key["trial-A-clean"]["summary"]["total_positions"],
                         "unseen_length_mm": 0.0},
            "robust_max_w_at_normal_mm": {"upper": robust(up, 0), "lower": robust(lo, 0)},
            "verdict": "confirmed",
            "decision_status": "confirmed",
            "reason": "整条在唯一卡窗行10-85内；法向0°在两带所有相容椭圆下最坏2.727mm≤3.10；"
                      "transect 59/59点实测58.0mm，原像连续实见、无罩无出框。",
            "reading_id": trace_by_key["trial-A-clean"]["reading_id"],
        },
        {
            "case": "trial-B-upper-oblique",
            "trace": {"from": [32, 53], "to": [48, 37]},
            "physical_normal_deg": 45,
            "bands_traversed": ["upper_rows_10_55"],
            "capture_id": state["capture_new"],
            "transect": {"length_mm": trace_by_key["trial-B-upper-oblique"]["summary"]["length_mm"],
                         "measured_positions": trace_by_key["trial-B-upper-oblique"]["summary"]["measured_positions"],
                         "total_positions": trace_by_key["trial-B-upper-oblique"]["summary"]["total_positions"],
                         "unseen_length_mm": 0.0},
            "robust_max_w_at_normal_mm": {"upper": robust(up, 45), "lower": robust(lo, 45)},
            "verdict": "confirmed",
            "decision_status": "confirmed",
            "reason": "线段行37-53仅穿过上视带；按实际穿过视带核证，上带45°在所有相容椭圆下最坏2.795mm≤3.10"
                      "（上带全法向鲁棒最坏2.799mm）；24/24点实测22.627mm，原像实见。该资格不外推到穿下带的45°痕。",
            "reading_id": trace_by_key["trial-B-upper-oblique"]["reading_id"],
        },
        {
            "case": "trial-A-masked",
            "trace": {"from": [72, 18], "to": [72, 76]},
            "physical_normal_deg": 0,
            "bands_traversed": ["upper_rows_10_55", "lower_rows_56_85"],
            "capture_id": state["capture_mask"],
            "mask_anchor": [72, 63],
            "transect": trace_by_key["trial-A-masked"]["summary"],
            "unseen_intervals": [iv for iv in trace_by_key["trial-A-masked"]["intervals"]
                                 if iv["evidence"] == "unseen"],
            "robust_max_w_at_normal_mm": {"upper": robust(up, 0), "lower": robust(lo, 0)},
            "verdict": "needs-revisit",
            "decision_status": "needs-revisit",
            "point_back": [72, 63],
            "reason": "卡范围与0°资格均覆盖该线，无明确越界；但同原照在(72,63)被独立罩遮挡，"
                      "transect沿程42.5-47.5mm（原行约61-65，中心(72,63)）为5mm未见间隔，缺证段不得先签，"
                      "待补无罩原照或核验罩来源后重开复核。",
            "reading_id": trace_by_key["trial-A-masked"]["reading_id"],
        },
    ]

    card = {
        "card_id": CARD_ID,
        "title": "ConduitSurvey 内窥相机本班分辨资格签发卡",
        "issued_at": now_iso(),
        "shift": "2026-12-01 本班",
        "reviewer": REVIEWER,
        "status": "signed",
        "mount_rule": "相机架一次只装一张签发卡；本卡是该架本班唯一卡，不拼接多张卡的合格权。",
        "survey_pipe_id": state["pipe_id"],
        "run_id": state["run_id"],
        "target_capture_id": state["capture_target"],
        "new_photo_capture_id": state["capture_new"],
        "masked_photo_capture_id": state["capture_mask"],
        "calibration": {
            "image_size_px": [96, 96],
            "axial_mm_per_px": 1.0,
            "clockwise_wall_mm_per_px": 1.0,
            "convention": "检测器 x=列=轴向（0°法向沿+x）；y=行=顺时针壁面（90°法向沿+y）；无反向。",
            "geometry_note": "调查几何取 axial_span=96mm/96列；直径96/pi mm、arc=360°，使沿壁尺亦为1mm/px。",
        },
        "limit_edge_width_mm": 3.10,
        "measurement_error_tolerance_mm": 0.10,
        "working_window": {
            "kind": "single_continuous_original_row_range",
            "row_start_inclusive": 10,
            "row_end_inclusive": 85,
            "span_rows": 76,
            "view_bands": [
                {"name": "upper", "label": "上窗", "rows_inclusive": [10, 55]},
                {"name": "lower", "label": "下窗", "rows_inclusive": [56, 85]},
            ],
            "maximality": "两带相邻连续且都有共同椭圆解释，0°法向跨两带鲁棒合格，故窗取靶料覆盖的最长连续范围10-85；"
                          "原行0-9与86-95无靶料/读数支撑，不纳入。",
        },
        "ellipse_model": {
            "equation": "w(theta)^2 = n(theta)^T Q n(theta), Q=[[a,b],[b,c]] 正定；"
                        "q0=a, q45=(a+c+2b)/2, q90=c, q135=(a+c-2b)/2；恒等式 q0+q90=q45+q135。",
            "interval_rule": "每个读数w_i的真平方值限定在[(w_i-0.10)^2,(w_i+0.10)^2]；"
                            "相容椭圆集=该线性多面体；门槛判定对集内所有Q取线性目标 n^TQn 的LP最大值。",
            "no_negative_variance": "两带相容集内 det(Q)=ac-b^2 的保守下界分别为 40.49（上）与 76.83（下），均>0，"
                                    "故所有相容椭圆均为实在正定椭圆。",
        },
        "band_compatibility": {
            "upper_rows_10_55": {
                "common_ellipse_exists": up["common_ellipse_exists"],
                "feasible_Q_example": up["feasible_Q_example"],
                "rigorous_min_det_over_box": up["rigorous_min_det_over_box"],
                "robust_target_widths_mm": {k: v["robust_max_w_mm"] for k, v in up["target_normal_robust"].items()},
                "global_robust_worst_over_all_normals_mm": 2.7993,
                "all_normals_pass": True,
            },
            "lower_rows_56_85": {
                "common_ellipse_exists": lo["common_ellipse_exists"],
                "feasible_Q_example": lo["feasible_Q_example"],
                "rigorous_min_det_over_box": lo["rigorous_min_det_over_box"],
                "robust_target_widths_mm": {k: v["robust_max_w_mm"] for k, v in lo["target_normal_robust"].items()},
                "certified_normal_roots_deg_mod_180": [root_pos, root_neg],
                "certified_normal_set_deg_mod_180": [[root_neg, 180.0], [0.0, root_pos]],
                "conservative_integer_deg_set": [[132, 180], [0, 7]],
                "all_normals_pass": False,
            },
        },
        "committed_normals_for_whole_window": {
            "set_deg_mod_180": [[round(root_neg, 3), 180.0], [0.0, round(root_pos, 3)]],
            "conservative_operational_set_integer_deg": [[132, 180], [0, 7]],
            "explicit_anchor_normals": {
                "0_deg": {"robust_max_w_upper_mm": robust(up, 0), "robust_max_w_lower_mm": robust(lo, 0),
                          "passes_limit": True},
                "135_deg": {"robust_max_w_upper_mm": robust(up, 135), "robust_max_w_lower_mm": robust(lo, 135),
                            "passes_limit": True},
            },
            "guarantee": "集内任一单位法向，在窗内任一经过视带、在所有与八条原靶读数（含±0.10）相容的正定椭圆下，"
                         "10-90边宽均≤3.10mm。",
        },
        "band_local_review_basis": {
            "rule": "试收/后续痕逐段按物理边法向与该段实际穿过的视带核证；段只穿过某带时用该带椭圆族。",
            "upper_only": "上视带对全部法向鲁棒放行（最坏2.799mm），故完全位于行10-55内的任意方向细痕可按上带依据核证。",
            "lower_only": "下视带仅小叶角域放行（同全窗承诺集）。",
            "cross_band": "跨带段法向必须属于全窗承诺集且每段原像实见。",
        },
        "released_scope_summary": "放行：连续原行10-85工作窗；全窗承诺法向为下带小叶角域（含0°与135°靶向）；"
                                  "上视带内行10-55的任意法向细痕按上带椭圆证据可量（含45°斜痕）。",
        "suspended_work": [
            "穿过下视带（原行56-85）且法向位于约7.07°–131.56°大轴区间的痕（典型45°/90°）：下带读数4.721/4.776mm，"
            "即使取-0.10下限仍为4.621/4.676mm，所有相容椭圆下均远超3.10mm；本班暂缓量取，需重拍/检修光学后重新签卡。",
            "工作窗之外的原行0-9与86-95：无靶料与读数支撑，落在该处的段不予放行（明确越界退回）。",
            "存在独立罩/alpha缺失/出框缺证的段：判待核并点回缺处，补齐原像证据前不得确认可量。",
            "不得把本卡与其他卡/其他班次的合格权拼接；架上仅装本卡。",
        ],
        "trial_reviews": trial_reviews,
        "basis": {
            "edge_reading_ids": state["edge_reading_ids"] if "edge_reading_ids" in state else [e["reading_id"] for e in state["edges"]],
            "edge_table": edge_rows,
            "supporting_artifacts": [
                "/workspace/qualification/ellipse_report.json",
                "/workspace/qualification/card_bounds.json",
                "/home/node/gsb203/fixtures/manifest.json",
                "ConduitSurvey library: conduit.sqlite3 (readings/decisions/assets)",
            ],
            "original_photos": {
                "target_sheet.png_sha256": state.get("target_sha256"),
                "new_trace_photo.png_sha256": state.get("new_sha256"),
                "support_mask_72_63.png_sha256": state.get("mask_sha256"),
            },
        },
        "reopen_instruction": "在工作台 Review/Saved readings 中打开八条 #1-#8 Optical edge resolution 读数可 Replay 并回看 "
                              "target_sheet.png 原照与叠加图；三条试收 transect 读数可回放剖面与可见性区间；"
                              "本卡 JSON/MD 作为读数附件与签发 ZIP 保存，可用原保存读数重开复核。",
    }
    return card, edge_rows


def render_markdown(card):
    L = []
    L.append(f"# 签发卡 {card['card_id']} · 内窥相机本班分辨资格\n")
    L.append(f"- 班次：{card['shift']}　签发/复核：{card['reviewer']}　签发时间(UTC)：{card['issued_at']}")
    L.append(f"- 状态：**已签发（signed / confirmed）**；门槛：10–90 边宽 ≤ **{card['limit_edge_width_mm']} mm**；测宽误差 ±{card['measurement_error_tolerance_mm']} mm")
    L.append(f"- 工作台调查：`{card['survey_pipe_id']}`；运行：`{card['run_id']}`；靶原照：`{card['target_capture_id']}`")
    L.append("- 装卡规则：相机架一次只装一张卡；本卡是本班唯一卡，不拼接其他卡合格权。\n")

    w = card["working_window"]
    L.append("## 1. 实际放行的工作窗（唯一连续原行范围）\n")
    L.append(f"**原行 {w['row_start_inclusive']}–{w['row_end_inclusive']}（含端点，连续 {w['span_rows']} 行）**，"
             f"= 上视带 {w['view_bands'][0]['rows_inclusive'][0]}–{w['view_bands'][0]['rows_inclusive'][1]} + "
             f"下视带 {w['view_bands'][1]['rows_inclusive'][0]}–{w['view_bands'][1]['rows_inclusive'][1]}（相邻无断档）。")
    L.append(w["maximality"] + "\n")

    L.append("## 2. 校准与椭圆模型\n")
    c = card["calibration"]
    L.append(f"- 工作图 {c['image_size_px'][0]}×{c['image_size_px'][1]}；轴向(x/列) {c['axial_mm_per_px']} mm/px，"
             f"顺时针壁面(y/行) {c['clockwise_wall_mm_per_px']} mm/px。{c['convention']}")
    L.append("- 模型：`w(θ)² = n(θ)ᵀ Q n(θ)`，Q 为正定二次型；四向读数满足 q0+q90=q45+q135。"
             "每条读数的 ±0.10 mm 展开为平方区间；卡的门槛对**所有相容椭圆**取鲁棒最大值（线性规划）。")
    L.append("- 两带相容集内 det(Q) 保守下界分别为 40.49（上）、76.83（下），均 >0：**不存在负方差椭圆，两带都有共同解释**。\n")

    L.append("## 3. 八条原靶读数与鲁棒门槛核证（mm，对所有相容椭圆的最坏 10–90 边宽）\n")
    L.append("| 视带 | 法向 | 存档读数 | ±区间(宽) | 工具重跑 | 上带鲁棒最坏 | 下带鲁棒最坏 | 3.10 结论(上/下) |")
    L.append("|---|---:|---:|---|---:|---:|---:|---|")
    for r in card["basis"]["edge_table"]:
        band = "上" if r["band"].startswith("upper") else "下"
        L.append(f"| {band}带 | {r['theta_deg']}° | {r['canonical_w_mm']:.3f} | "
                 f"[{r['interval_w_mm'][0]:.2f},{r['interval_w_mm'][1]:.2f}] | {r['tool_replay_w_mm']:.3f} | "
                 f"{r['robust_max_w_upper_mm']:.3f} | {r['robust_max_w_lower_mm']:.3f} | "
                 f"{'过' if r['pass_3p10_upper'] else '不过'} / {'过' if r['pass_3p10_lower'] else '不过'} |")
    L.append("")
    L.append(f"- 上视带：四个靶向鲁棒最坏 ≤ 2.795 mm，**全法向包络最坏仅 2.799 mm** → 上带对所有方向放行。")
    lc = card["band_compatibility"]["lower_rows_56_85"]
    L.append(f"- 下视带：0° 最坏 2.727、135° 最坏 2.919 过门槛；45° 最坏 4.821、90° 最坏 4.876 不过。")
    cs = card["committed_normals_for_whole_window"]
    L.append(f"- **全窗承诺法向集（两带交集）**：模 180° 的角域 "
              f"θ ∈ [{cs['set_deg_mod_180'][0][0]}°,180°] ∪ [0°,{cs['set_deg_mod_180'][1][1]}°]"
              f"（精确根 {lc['certified_normal_roots_deg_mod_180']}；边界处最坏=3.100）；"
              f"运营取整保守集 θ∈[132°,180°]∪[0°,7°]（该集内最坏 3.096 mm）。"
              f"明确包含靶向 **0°**（两带最坏均 2.727）与 **135°**（上 2.795/下 2.919）。\n")

    L.append("## 4. 三条试收痕的逐段核证结论\n")
    for t in card["trial_reviews"]:
        tr = t["trace"]
        L.append(f"### {t['case']}：({tr['from'][0]},{tr['from'][1]}) → ({tr['to'][0]},{tr['to'][1]})")
        L.append(f"- 物理边法向 **{t['physical_normal_deg']}°**；实际穿过视带：{', '.join(t['bands_traversed'])}。")
        if "transect" in t and isinstance(t["transect"], dict) and "measured_positions" in t["transect"]:
            ts = t["transect"]
            L.append(f"- 剖面证据：长度 {ts.get('length_mm')} mm，实测点 {ts.get('measured_positions')}/{ts.get('total_positions')}，"
                     f"未见长度 {ts.get('unseen_length_mm', 0)} mm。")
        if t["case"] == "trial-A-masked":
            iv = t["unseen_intervals"][0]
            L.append(f"- 独立罩：锚点 {t['point_back']}；未见间隔沿程 {iv['from_mm']}–{iv['to_mm']} mm（{iv['samples']} 点）。")
        L.append(f"- 鲁棒最坏边宽：上带 {t['robust_max_w_at_normal_mm']['upper']:.3f} / 下带 "
                 f"{t['robust_max_w_at_normal_mm']['lower']:.3f} mm（门槛 3.10）。")
        verdict_cn = {"confirmed": "✅ 确认可量（Record decision: confirmed）",
                      "needs-revisit": "⚠️ 待核（needs-revisit），点回缺处 (72,63)"}[t["verdict"]]
        L.append(f"- 结论：**{verdict_cn}**。{t['reason']}\n")

    L.append("## 5. 本次暂缓与退回的活（卡上明示）\n")
    for item in card["suspended_work"]:
        L.append(f"- {item}")
    L.append("")
    L.append("## 6. 重开与回看依据\n")
    L.append("- 八条普通单边 edge-reference 已存读数（可 Replay，含 markers/args 与 observation.png）：")
    for rid in card["basis"]["edge_reading_ids"]:
        L.append(f"  - `{rid}`")
    L.append("- 三条试收 transect 读数：")
    for t in card["trial_reviews"]:
        L.append(f"  - {t['case']}: `{t['reading_id']}` → {t['decision_status']}")
    L.append("- 原照：`target_sheet.png`（八边靶）、`new_trace_photo.png`（新原照）、`support_mask_72_63.png`（独立罩）"
             "均以内容寻址资产保存在 ConduitSurvey 库中，并随签发 ZIP 附原始文件。")
    L.append(f"\n— 签发人：{REVIEWER}　卡号 {CARD_ID}　（本卡 JSON 与本 Markdown 同时保存为卡读数附件）")
    return "\n".join(L) + "\n"


def main():
    report = json.loads((QUAL / "ellipse_report.json").read_text(encoding="utf-8"))
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))

    # sha256 of fixture originals for the record
    import hashlib
    for key, fn in [("target_sha256", "target_sheet.png"),
                    ("new_sha256", "new_trace_photo.png"),
                    ("mask_sha256", "support_mask_72_63.png")]:
        state[key] = hashlib.sha256((Path("/home/node/gsb203/fixtures") / fn).read_bytes()).hexdigest()

    card, edge_rows = build_card(state, report)
    md = render_markdown(card)

    card_json_path = QUAL / f"card-{CARD_ID}.json"
    card_md_path = QUAL / f"CARD-{CARD_ID}.md"
    card_json_path.write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    card_md_path.write_text(md, encoding="utf-8")
    print("wrote", card_json_path, card_md_path)

    # ---- persist card as a saved reading via the workbench Library ----
    lib = Library(DATA)
    pid = state["pipe_id"]
    pipe = lib.get_pipe(pid)
    expected = pipe["revision"]
    cap_item = next(c for c in pipe["captures"] if c["id"] == state["capture_target"])
    place_summary = Placement.from_item(cap_item, pipe).summary()
    source_receipt = {
        "id": state["capture_target"],
        "title": cap_item["geometry"]["title"],
        "geometry": cap_item["geometry"],
        "source": cap_item["source"],
        "run_id": state["run_id"],
        "placement": place_summary,
    }
    a_json = Asset(card_json_path.name, "application/json", card_json_path.read_bytes())
    a_md = Asset(card_md_path.name, "text/markdown; charset=utf-8", card_md_path.read_bytes())

    summary = {
        "card_id": CARD_ID,
        "status": "signed_confirmed",
        "window_original_rows_inclusive": "10-85",
        "upper_band_rows": "10-55",
        "lower_band_rows": "56-85",
        "limit_edge_width_mm": 3.10,
        "width_error_tolerance_mm": 0.10,
        "upper_all_normals_robust_worst_mm": 2.7993,
        "lower_theta0_robust_max_mm": 2.727,
        "lower_theta135_robust_max_mm": 2.919,
        "lower_theta45_robust_max_mm": 4.821,
        "lower_theta90_robust_max_mm": 4.876,
        "committed_normal_set_deg_mod180": "[131.558,180] U [0,7.066]",
        "trial_A_cross_window_normal0": "confirmed",
        "trial_B_upper_oblique_normal45": "confirmed",
        "trial_A_masked_72_63": "needs-revisit",
    }
    columns = ["band", "theta_deg", "canonical_w_mm", "interval_w_mm", "tool_replay_w_mm",
               "robust_max_w_upper_mm", "robust_max_w_lower_mm", "pass_3p10_upper", "pass_3p10_lower"]
    record = {
        "title": f"签发卡 {CARD_ID} · 工作窗原行10–85 · 全窗法向小叶集（上限3.10mm）",
        "operation": "qualification-card",
        "operation_title": "本班分辨资格签发卡",
        "created_at": now_iso(),
        "source_revision": expected,
        "capture_ids": [state["capture_target"]],
        "run_ids": [state["run_id"]],
        "sources": [source_receipt],
        "args": {"card_id": CARD_ID, "working_window_rows": [10, 85],
                 "limit_mm": 3.10, "tolerance_mm": 0.10,
                 "method": "interval squared-width LP over compatible PD ellipses"},
        "summary": summary,
        "columns": columns,
        "rows": edge_rows,
        "row_count": len(edge_rows),
        "coordinates": {"kind": "source", "capture_id": state["capture_target"],
                       "width": 96, "height": 96, "geometry": place_summary},
        "explanation": "本班唯一分辨资格签发卡：连续原行10–85工作窗；两带椭圆相容且对全部相容椭圆做3.10mm鲁棒门槛核证；"
                       "卡JSON/MD含卡面条款、八条依据读数与三条试收核证。",
        "extra": {"card": card,
                  "basis_edge_reading_ids": [e["reading_id"] for e in state["edges"]],
                  "trial_reading_ids": {t["key"]: t["reading_id"] for t in state["traces"]}},
        "attachments": {a_json.name: a_json.info(), a_md.name: a_md.info()},
    }
    saved, new_rev = lib.add_reading(pid, expected, record, [a_json, a_md])
    card_rid = saved["id"]
    print("card reading persisted:", card_rid, "pipe revision", new_rev)
    state["card_reading_id"] = card_rid

    # ---- card signature decision via the workbench API ----
    card_note = (
        "签发卡 CS-RES-CARD-20314-01 经八条 Optical edge resolution 原靶读数（±0.10mm）椭圆相容核证后签发："
        "唯一工作窗为连续原行10–85（上带10–55+下带56–85）。两带均存在共同实在正定椭圆（相容集det下界>0）。"
        "3.10mm鲁棒门槛：上带全法向最坏≤2.799；下带仅小叶角域[131.558,180]∪[0,7.066]全椭圆过线"
        "（0°最坏2.727、135°最坏2.919），45°/90°最坏4.821/4.876不过。卡承诺全窗法向=该小叶集；"
        "上带行10–55内任意方向痕按上带椭圆逐段核证。暂缓穿下带的45/90类斜痕、窗外行0–9/86–95及缺罩缺证段。"
        "试收：跨窗0°干净痕 confirmed；上窗45°斜痕 confirmed；(72,63)独立罩版 needs-revisit 点回缺处。"
    )
    d_card = http("POST", f"/api/surveys/{pid}/readings/{card_rid}/decisions",
                  {"revision": current_rev(pid), "status": "confirmed",
                   "reviewer": REVIEWER, "note": card_note})["decision"]
    state["card_decision_id"] = d_card["id"]
    print("card decision", d_card["id"], d_card["status"])

    # ---- three trial review decisions ----
    notes = {
        "trial-A-clean": (
            "按签发卡 CS-RES-CARD-20314-01 逐段核证：(72,18)→(72,76) 沿原行方向，物理边法向0°（轴向）；"
            "行18–55属上视带、行56–76属下视带。两带所有相容椭圆下0°最坏边宽均2.727mm≤3.10。"
            "transect 59/59点实测58.0mm、无未见间隔，原像两侧连续实见、无独立罩/出框。"
            "整条在卡的同一次放行范围且原像实见 → 确认可量（confirmed）。"
        ),
        "trial-B-upper-oblique": (
            "按卡 CS-RES-CARD-20314-01 逐段核证：(32,53)→(48,37) 位移(+16,-16)，切线-45°，物理边法向45°；"
            "全线原行37–53，仅穿过上视带（10–55）。按‘按实际穿过视带核证’，上带45°在所有相容椭圆下最坏2.795mm≤3.10"
            "（上带全法向鲁棒最坏2.799）；transect 24/24点实测22.627mm，原像实见 → 确认可量（confirmed）。"
            "此为上带局部方向资格，不外推到穿过下带的45°痕（下带45°最坏4.821，已列暂缓）。"
        ),
        "trial-A-masked": (
            "按卡核证 A'：线 (72,18)→(72,76) 与 A 同，法向0°、全行在窗10–85内且0°两带鲁棒合格，无明确越界。"
            "但本版原照RGB不变而 (72,63) 被独立支持罩遮住（同尺寸灰度罩，13像素、半径约2.2px）；"
            "transect 实测54/59点，沿程42.5–47.5mm（对应原行约61–65，中心即(72,63)）为5mm unseen 间隔，"
            "该处原像支持缺失。依规则不判越界退回，记 needs-revisit 待核并点回缺处 (72,63)："
            "请补无独立罩原照或核验罩图来源后重开此读数复核，缺证段暂不可量。"
        ),
    }
    statuses = {"trial-A-clean": "confirmed", "trial-B-upper-oblique": "confirmed",
                "trial-A-masked": "needs-revisit"}
    for t in state["traces"]:
        key = t["key"]
        d = http("POST", f"/api/surveys/{pid}/readings/{t['reading_id']}/decisions",
                 {"revision": current_rev(pid), "status": statuses[key],
                  "reviewer": REVIEWER, "note": notes[key]})["decision"]
        t["decision_id"] = d["id"]
        t["decision_status"] = d["status"]
        print("trace decision", key, d["id"], d["status"])

    # ---- issue the card evidence ZIP (signed packet with originals) ----
    receipt = http("POST", f"/api/surveys/{pid}/readings/{card_rid}/issue",
                   {"revision": current_rev(pid), "include_originals": True})["receipt"]
    state["card_receipt_id"] = receipt["id"]
    state["card_archive_sha256"] = receipt["file"]["sha256"]
    print("card ZIP receipt", receipt["id"], "members", receipt["matched_files"],
          "sha", receipt["file"]["sha256"][:16])

    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    ledger = {
        "card_id": CARD_ID,
        "card_reading_id": card_rid,
        "card_decision_id": state["card_decision_id"],
        "card_receipt_id": state["card_receipt_id"],
        "card_archive_sha256": state["card_archive_sha256"],
        "survey_pipe_id": pid,
        "run_id": state["run_id"],
        "captures": {"target": state["capture_target"], "new": state["capture_new"],
                     "masked": state["capture_mask"], "mask_marker": state["marker_mask_72_63"]},
        "edge_readings": [{"index": e["index"], "theta": e["theta"], "reading_id": e["reading_id"]}
                          for e in state["edges"]],
        "trial_reviews": [{"key": t["key"], "reading_id": t["reading_id"],
                           "decision_id": t.get("decision_id"), "status": t["decision_status"]}
                          for t in state["traces"]],
        "artifacts": {"card_json": str(card_json_path), "card_md": str(card_md_path)},
    }
    (QUAL / "review-ledger.json").write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
    print("wrote", QUAL / "review-ledger.json")


if __name__ == "__main__":
    main()
