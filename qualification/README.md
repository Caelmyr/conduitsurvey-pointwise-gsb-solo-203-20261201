# GSB-203-14 · ConduitSurvey 本班分辨资格签发卡 — 交付包

签发对象：ConduitSurvey 内窥相机本班（2026-12-01 班）分辨资格。
卡号：**CS-RES-CARD-20314-01**（工作台读数 `ccf7df4c5eaa4572a115ff263bf0cac1`，Review decision = confirmed）。

## 一句话结论

- 两张视带（上：原行 10–55；下：原行 56–85）的 8 条 0/45/90/135° 边宽读数（±0.10 mm）**都能由同一个实在正定椭圆解释**；
- 卡签出**唯一连续工作窗 = 原行 10–85**，全窗承诺法向为下带鲁棒合格小叶角域
  **θ ∈ [131.558°,180°] ∪ [0°,7.066°]（模 180°，含 0° 与 135° 靶向）**，集内所有相容椭圆下最坏边宽 ≤ 3.10 mm；
- 上视带对**全部法向**鲁棒放行（最坏 2.799 mm），故完全位于上窗的 45° 斜痕按上带椭圆逐段核证可量；
- 三条试收：跨窗 (72,18)→(72,76) 干净痕 **confirmed**；上窗 (32,53)→(48,37) 斜痕 **confirmed**；
  (72,63) 独立罩版 **needs-revisit**，点回缺处 `(72,63)`。

## 文件地图

| 文件 | 内容 |
|---|---|
| `CARD-CS-RES-CARD-20314-01.md` | 正式签发卡（中文完整版：窗、法向集、椭圆核证表、三条试收、暂缓范围、重开依据） |
| `card-CS-RES-CARD-20314-01.json` | 卡的机器可读结构（与工作台卡读数附件字节一致，sha256 见 review-ledger/API） |
| `ellipse_report.json` | 两带区间化椭圆相容 LP 的完整结果（每条靶的鲁棒最坏宽度、可行 Q、正定下界、角域扫描） |
| `card_bounds.json` | 下带合格角域精确根（7.066389° / 131.558034°）与整数度边界探针 |
| `review-ledger.json` | 工作台全部 ID 台账（调查/运行/原照/8 读数/3 试收/卡决策/签发 ZIP 回执） |
| `review-decisions.json` | 12 条 Review decision 全文（8 边宽 + 3 试收 + 卡签发） |
| `originals/` | 三张 96×96 原照/罩与夹具 manifest（靶图、新原照、(72,63) 独立罩）；同样字节已在工作台资产库 |
| `ConduitSurvey-field-kit-Q20314.zip` | 整个调查的 field kit（3 原照 + 独立罩 + captures.json），可在任意 ConduitSurvey 导入 |
| `scripts/` | 可复现脚本：`ellipse_card.py`（椭圆/LP 核心）、`card_bounds.py`（角域根）、`make_fixtures.py`（夹具生成并用应用 edge-reference 闭环标定）、`setup_phase_a.py`、`build_and_issue_card.py`、`ui_smoke.py` |
| `ui-card.png` / `ui-masked-trace.png` | 无头 Chromium 打开工作台 Saved readings 的冒烟截图（环境缺中文字体，截图中中文为豆腐块，数据为正确 UTF-8） |

## 在工作台中重开

服务已在本机 `http://127.0.0.1:8266/` 运行，数据目录 `/workspace/runtime-data`
（SQLite：`/workspace/runtime-data/conduit.sqlite3`，原照与附件为内容寻址资产）。
若需重启：

```sh
cd /workspace
PYTHONPATH=/opt/pointwise-env/site-packages \
CONDUIT_DATA=/workspace/runtime-data CONDUIT_PORT=8266 \
python3 -m conduit.web
```

浏览器打开后进入 **Saved readings**，选最上方
**「签发卡 CS-RES-CARD-20314-01 · 工作窗原行10–85 …」**：
卡页含指标、八条依据表、MD/JSON 附件下载、Review decision（confirmed）与
**Issue inspection ZIP** 回执（receipt `73d515a886c64a26aadb872e1b19b130`，
ZIP 已通过工作台自带 `packets.verify`）。八条 `edge-reference` 读数与三条
`transect` 读数的 **Replay source 全部 matched=true**（summary/rows/extra/coordinates/drawing）。

## 场景重建说明（诚实声明）

本容器初始没有预置该任务的调查库或图片。任务 prompt 给出了全部确定性数据
（96×96、双 1 mm/px、行窗、八读数、±0.10、三条试收坐标与罩点），
因此 `scripts/make_fixtures.py` 按这些规格生成了原照：八条直边用高斯边 spread
渲染，并直接调用本仓库 `conduit.imaging.optical_quality.inspect_edge`（即工作台
“Optical edge resolution”工具）闭环标定模糊度；默认参数重跑读数为
2.631/2.694/2.642/2.691（上）与 2.631/4.717/4.813/2.818（下），
与题给存档值偏差 ≤ 0.037 mm，均在 ±0.10 内。卡的门槛计算严格使用题给存档读数。
