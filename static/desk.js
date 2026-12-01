const app = document.querySelector("#app");
const dialogue = document.querySelector("#dialog");
const note = document.querySelector("#notification");

const state = {
  surveys: [], tools: [], survey: null, capture: null, second: null,
  page: "workbench", tool: "joint-rows", layer: "original", shownSide: "first",
  point: null, drawing: false, points: [], secondPoints: [], result: null, url: null,
  saved: null, receipt: null, options: {}, busy: false, multiCaptures: [],
};

const attr = value => String(value ?? "").replace(/[&<>"']/g, char => (
  { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[char]
));
const label = key => key.replaceAll("_", " ").replace(/^./, first => first.toUpperCase());
const find = (selector, root = document) => root.querySelector(selector);
const code = value => encodeURIComponent(value);
const currentTool = () => state.tools.find(item => item.key === state.tool);
const surveyURL = () => "/api/surveys/" + code(state.survey.id);
const stageCapture = () => shots().find(shot => shot.id === (state.shownSide === "second" ? state.second : state.capture));
const baseShot = () => shots().find(shot => shot.id === state.capture);
const shots = () => state.survey?.captures || [];

let notificationTimer;
function flash(message, error = false) {
  note.textContent = message;
  note.className = error ? "visible error" : "visible";
  clearTimeout(notificationTimer);
  notificationTimer = setTimeout(() => { note.className = ""; }, error ? 8000 : 4400);
}

async function request(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(data.error || "The inspection request failed.");
  }
  return response;
}

async function json(path, body) {
  const options = body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  };
  return (await request(path, options)).json();
}

function upload(path, fields, files) {
  const body = new FormData();
  body.append("metadata", JSON.stringify(fields));
  for (const [key, file] of Object.entries(files)) {
    if (file && file.size) body.append(key, file);
  }
  return request(path, { method: "POST", body }).then(response => response.json());
}

function clearResult() {
  state.result = null;
  if (state.url) URL.revokeObjectURL(state.url);
  state.url = null;
}

function clearTrace() {
  state.points = [];
  state.secondPoints = [];
  state.shownSide = "first";
  state.drawing = false;
}

function resetSource(shot) {
  clearTrace();
  clearResult();
  state.capture = shot;
  const current = baseShot();
  const opposite = shots().find(item => item.id !== shot && item.run_id !== current?.run_id &&
    item.geometry.role === "wall" && Math.abs(item.geometry.station_mm - current?.geometry.station_mm) < 100);
  state.second = opposite?.id || shots().find(item => item.id !== shot && item.geometry.role !== "reference")?.id || null;
  state.point = null;
}

function selected(type, key) {
  return type === key ? " selected" : "";
}

function selectEntries(values, value, renderName = item => item.title) {
  return values.map(item => `<option value="${attr(item.id)}"${selected(value, item.id)}>${attr(renderName(item))}</option>`).join("");
}

function controls(items, type, active) {
  return items.map(item => `<button type="button" data-${type}="${attr(item[0])}" aria-pressed="${active === item[0]}">${attr(item[1])}</button>`).join("");
}

function display(value) {
  if (value === null || value === undefined) return "Unavailable";
  if (typeof value === "boolean") return value ? "Yes" : "No";
  if (Array.isArray(value)) return value.map(display).join(" / ");
  if (typeof value === "number") return new Intl.NumberFormat("en", { maximumFractionDigits: 5 }).format(value);
  if (typeof value === "object") return Object.entries(value).map(([key, v]) => label(key) + " " + display(v)).join(" · ");
  return value;
}

function table(columns, rows, coordinates = null) {
  if (!rows.length || !columns.length) return "";
  const cellKind = coordinates?.kind === "cell-grid" || coordinates?.kind === "cell-darkening";
  const markup = rows.map(item => {
    const sample = coordinates?.kind === "trace-comparison" && Number.isFinite(item.sample)
      ? ` data-sample="${item.sample}" tabindex="0"` : "";
    const point = coordinates?.kind !== "pipe-wall" && !cellKind && Number.isFinite(item.source_x) && Number.isFinite(item.source_y)
      ? ` data-points="${attr(JSON.stringify([item.source_x, item.source_y]))}" tabindex="0"` : "";
    const cell = cellKind && Number.isFinite(item.row) && Number.isFinite(item.column)
      ? ` data-cell-row="${item.row}" data-cell-column="${item.column}" tabindex="0"` : "";
    return `<tr${point}${sample}${cell}>${columns.map(key => `<td>${attr(display(item[key]))}</td>`).join("")}</tr>`;
  }).join("");
  return `<div class="table-frame"><table><thead><tr>${columns.map(key => `<th scope="col">${attr(label(key))}</th>`).join("")}</tr></thead><tbody>${markup}</tbody></table></div>`;
}

function metrics(summary) {
  return `<dl class="metrics">${Object.entries(summary).map(([key, value]) => (
    `<div class="metric"><dt>${attr(label(key))}</dt><dd>${attr(display(value))}</dd></div>`
  )).join("")}</dl>`;
}

function library() {
  const survey = state.survey;
  const groups = (survey?.runs || []).map(run => {
    const list = shots().filter(item => item.run_id === run.id).map(item => (
      `<button data-capture="${attr(item.id)}" aria-pressed="${state.capture === item.id}">
        <span class="capture-name">${attr(item.geometry.title)}</span>
        <span class="capture-meta">${attr(display(item.geometry.station_mm))} mm · ${attr(display(item.geometry.clock_deg))}°</span>
      </button>`
    )).join("");
    return `<div class="run"><h3>${attr(run.title)}</h3>${list || '<p class="muted">No photos</p>'}</div>`;
  }).join("");
  return `<aside class="library" aria-label="Survey library">
    <div class="section-head"><h2>Inspection library</h2><button class="subtle" data-action="new-survey">New</button></div>
    <select id="survey-choice" aria-label="Survey">${selectEntries(state.surveys, survey?.id)}</select>
    <div class="actions"><button data-action="open-demo">Training survey</button>
      <button data-action="open-cell-demo">Cell darkening trainer</button><button data-action="new-run">Add run</button></div>
    <div class="runs">${groups}</div>
  </aside>`;
}

function pageHeader() {
  const survey = state.survey;
  return `<header class="page-title">
    <div><p class="kicker">${attr(survey.asset_code)} · Pipe wall inspection</p>
      <h1>${attr(survey.title)}</h1>
      <p class="facts">Ø ${attr(display(survey.diameter_mm))} mm · ${attr(display(survey.length_mm))} mm · Datum ${attr(survey.datum)}</p>
      ${survey.synthetic ? '<span class="badge synthetic">Synthetic training material</span>' : ""}
    </div>
    <div class="actions"><button data-action="notes">Survey notes</button>
      <button data-action="run-dossier"${baseShot() ? "" : " disabled"}>Run dossier</button>
      <button class="priority" data-action="upload-capture"${survey.runs.length ? "" : " disabled"}>Import photo</button></div>
  </header>`;
}

function sourceCard() {
  const capture = stageCapture();
  const tool = currentTool();
  const pairControl = tool?.source === "pair" && state.second;
  if (!capture) return `<section class="card card-body"><h2>Source photograph</h2><p class="muted">Import a wall image into an inspection run.</p></section>`;
  const base = surveyURL() + "/captures/" + code(capture.id);
  const geo = capture.geometry;
  return `<section class="card source-card" aria-labelledby="source-title">
    <div class="card-title"><h2 id="source-title">${attr(geo.title)}</h2>
      <span class="badge">${attr(display(capture.source.width))} × ${attr(display(capture.source.height))}</span></div>
    <div class="view-bar">
      <div class="actions" aria-label="Image layers">${controls([["original", "Original"], ["support", "Support"], ["luminance", "Luminance"]], "layer", state.layer)}</div>
      ${pairControl ? '<div class="actions" aria-label="Source side">' + controls([["first", "First photo"], ["second", "Second photo"]], "side", state.shownSide) + "</div>" : ""}
    </div>
    <div class="canvas-stage"><div class="image-wrap">
      <img id="source-image" src="${base}/image?layer=${code(state.layer)}" alt="Original inspection view of ${attr(geo.title)}">
      <canvas id="source-canvas" tabindex="0" aria-label="Source pixel inspector and measurement drawing"></canvas>
    </div></div>
    <div class="source-foot">
      <div id="source-point" class="point-value">${attr(pointText(state.point) || "Click the image to read a source position.")}</div>
      <div class="actions"><a class="button" href="${base}/file/original" download>Original file</a>
        ${capture.source.independent_mask ? `<a class="button" href="${base}/file/support" download>Support file</a>` : ""}
        <button data-action="add-marker">Mark point</button></div>
    </div>
  </section>`;
}

function toolSelector() {
  const groups = Map.groupBy(state.tools, item => item.category);
  return Array.from(groups, ([name, entries]) => (
    `<optgroup label="${attr(name)}">${entries.map(tool => `<option value="${attr(tool.key)}"${selected(state.tool, tool.key)}>${attr(tool.title)}</option>`).join("")}</optgroup>`
  )).join("");
}

function isDrawable(kind) {
  return ["polygon", "trace", "markers", "markers-polygon", "reference-edge", "dimension-points", "scale-spans"].includes(kind);
}

function drawingHelp(kind) {
  return ({
    polygon: "Click around the area in order. Three points or more form a polygon.",
    trace: "Click the points of a line in order.",
    markers: "Mark the first photo, then mark its matching points on the second photo.",
    "markers-polygon": "Draw the first-photo region. Use marker coordinates in Additional settings for image alignment.",
    "reference-edge": "Mark the two ends of the edge on the original reference photo.",
    "dimension-points": "Click two or more wall positions to measure the spans.",
    "scale-spans": "Enter the independently measured length and endpoint pairs below.",
  })[kind] || "";
}

function fieldHtml(key, title, value = "", spec = "") {
  return `<label><span class="label">${attr(title)}</span><input name="${attr(key)}" value="${attr(value)}" ${spec}></label>`;
}

function stateOptions() {
  return state.options[state.tool] ||= {};
}

function isMulti(kind) {
  return kind === "multi";
}

function multiCapturePanel(tool, local) {
  const chosen = new Set(state.multiCaptures.length ? state.multiCaptures : shots().map(s => s.id));
  const checkboxes = shots().filter(item => item.geometry.role !== "reference").map(item =>
    `<label class="check-row"><input type="checkbox" data-multi-capture="${attr(item.id)}" ${chosen.has(item.id) ? "checked" : ""}>
      <span>${attr(item.geometry.title)}</span></label>`).join("");
  const gridChoices = (state.survey?.readings || [])
    .filter(item => item.operation === "cell-grid-builder")
    .map(item => `<option value="${attr(item.id)}"${selected(local.cell_grid_reading_id || "", item.id)}>${attr(item.title)}</option>`).join("");
  const gridPicker = tool.key === "repeat-cell-darkening" ? `
    <label><span class="label">Adopted cell grid</span>
      <select data-option name="cell_grid_reading_id">
        <option value="">Inline band settings below</option>${gridChoices}
      </select></label>
    <label><span class="label">New calibrated photograph</span>
      <select data-option name="new_capture_id">${shots().map(s =>
        `<option value="${attr(s.id)}"${selected(local.new_capture_id || "", s.id)}>${attr(s.geometry.title)}</option>`).join("")}
      </select></label>` : "";
  const builderHints = tool.key === "cell-grid-builder" ? `
    <details class="hint-block" ${local.cellHintsOpen ? " open" : ""} id="cell-hints-panel">
      <summary>Axial start offsets and legacy frames</summary>
      <p class="field-hint">These arrays are merged into the request. Add the historical small frames here so the grid choice can keep each inside one complete cell.</p>
      <label><span class="label">Axial offsets · mm (JSON array)</span>
        <input data-option name="axial_offsets_json" value="${attr(local.axial_offsets_json ?? "[0, 1, 2, 3]")}"></label>
      <label><span class="label">Legacy frames · JSON array</span>
        <textarea data-option name="legacy_frames_json" placeholder='[{"name":"frame","station_from_mm":205.25,"station_to_mm":206.75,"angle_from_deg":358,"angle_to_deg":362}]'>${attr(local.legacy_frames_json ?? "")}</textarea></label>
      <label><span class="label">Forced offset · mm (optional)</span>
        <input data-option name="forced_offset_mm" value="${attr(local.forced_offset_mm ?? "")}"></label>
    </details>` : "";
  return `<div class="multi-panel"><p class="field-hint">Tick every old witness photograph${tool.key === "repeat-cell-darkening" ? " and the calibrated new photograph" : ""}.</p>
    <div class="check-list">${checkboxes}</div>${gridPicker}${builderHints}</div>`;
}

function footprintRecall(tool) {
  if (tool.key !== "repeat-footprints") return "";
  const savedGrids = (state.survey?.readings || []).filter(item => item.operation === "cell-grid-builder");
  if (!savedGrids.length) return "";
  const optionsMarkup = savedGrids.map(item =>
    `<option value="${attr(item.id)}">${attr(item.title)}</option>`).join("");
  return `<div class="multi-panel"><label><span class="label">Recall an adopted cell grid</span>
    <select data-grid-recall><option value="">Normal pixel footprints</option>${optionsMarkup}</select></label>
    <p class="field-hint">Choosing a grid opens Repeat cell darkening on that saved grid, with lower and upper new-darkening bounds per cell.</p></div>`;
}

function toolPanel() {
  const tool = currentTool();
  if (!tool) return "";
  const local = stateOptions();
  const capture = baseShot();
  const fields = tool.options.map(option => fieldHtml(option.key, option.label,
    local[option.key] ?? option.default ?? "", 'type="number" step="any" data-option')).join("");
  const model = tool.input.includes("marker") ? `<label><span class="label">Alignment model</span>
    <select data-option name="model">${["translation", "rigid", "affine"].map(name =>
    `<option${selected(local.model || "translation", name)}>${name}</option>`).join("")}</select></label>` : "";
  const sizeInput = tool.input === "scale-spans" ? '<p class="field-hint">Use Additional settings to enter measured spans. The training photo supplies example spans when this field is empty.</p>' : "";
  return `<aside class="card tool-panel" aria-label="Measurement controls">
    <div class="card-title"><h2>Measurement</h2></div>
    <div class="card-body">
      <label><span class="label">Tool</span><select id="tool-choice">${toolSelector()}</select></label>
      ${tool.source === "pair" ? `<label><span class="label">Second photo</span><select id="second-choice">
        ${selectEntries(shots().filter(item => item.id !== state.capture && item.geometry.role !== "reference"),
          state.second, item => item.geometry.title)}</select></label>` : ""}
      ${tool.source === "pair" ? footprintRecall(tool) : ""}
      ${isMulti(tool.source) ? multiCapturePanel(tool, local) : ""}
      ${tool.source === "run" && capture ? `<label><span class="label">Coverage source</span>
        <select data-option name="coverage_source"><option value="run"${selected(local.coverage_source || "run", "run")}>Current run</option>
          <option value="photo"${selected(local.coverage_source, "photo")}>Current photo</option></select></label>` : ""}
      ${isDrawable(tool.input) && capture ? `<p class="field-hint">${drawingHelp(tool.input)}</p>
        <div class="actions"><button data-action="drawing" aria-pressed="${state.drawing}">${state.drawing ? "Draw active" : "Draw on photo"}</button>
          <button class="subtle" data-action="clear-points">Clear</button><span class="muted" id="point-count"></span></div>` : ""}
      ${sizeInput}
      <details ${local.parametersOpen ? " open" : ""} id="options-panel">
        <summary>Additional settings</summary>
        ${model}${fields ? `<div class="grid">${fields}</div>` : ""}
        <label><span class="label" style="margin-top:.6rem">Measurement settings JSON</span>
          <textarea data-option name="settingsJson" placeholder="{}">${attr(local.settingsJson || "")}</textarea>
        </label>
      </details>
      <div class="actions summary-buttons"><button class="priority" data-action="preview"${(!capture && !isMulti(tool.source)) || state.busy ? " disabled" : ""}>Preview</button>
        <button data-action="save-reading"${!state.result || state.busy ? " disabled" : ""}>Save</button></div>
    </div>
  </aside>`;
}

function pointText(value) {
  if (!value) return "";
  if (value.locations) {
    const witnesses = value.locations.map(item => item.original ?
      `${item.side} ${item.original.title} (${display(item.original.source_x)}, ${display(item.original.source_y)})` :
      `${item.side} unseen`);
    return `${display(value.station_mm)} mm · ${value.clock} · ${witnesses.join(" / ")}`;
  }
  if (value.primary) return [pointText(value.primary), pointText(value.secondary) || value.reason].join(" / ");
  const nearby = value.aperture;
  const support = nearby ? ` · ${nearby.samples}/${nearby.requested} nearby pixels measured` : "";
  return `x ${display(value.source_x)} · y ${display(value.source_y)} · ${display(value.station_mm)} mm · ${value.clock} · ${value.measured ? "RGB " + value.rgb.join(" / ") : value.reason}${support}`;
}

function details(result) {
  const extra = result.extra || {};
  const list = Object.entries(extra).filter(([, value]) => Array.isArray(value) && value.length &&
    typeof value[0] === "object" && value[0] !== null && !Array.isArray(value[0]));
  return list.map(([name, values]) => `<details style="margin:.7rem 0"><summary>${attr(label(name))}</summary>
    ${table(Object.keys(values[0]), values.slice(0, 200))}</details>`).join("");
}

function resultCard() {
  const result = state.result;
  if (!result) return "";
  return `<section class="card result" id="preview-result">
    <div class="card-title"><h2>${attr(result.title)}</h2><span class="badge">Preview</span></div>
    <div class="card-body">
      <p class="explanation muted">${attr(result.explanation)}</p>
      ${state.url ? `<div class="saved-figure"><img id="preview-image" src="${attr(state.url)}" alt="Analysis of the selected source"></div>` : ""}
      ${metrics(result.summary)}
      ${table(result.columns, result.rows, result.coordinates)}
      ${result.row_count > result.rows.length ? `<p class="muted">The saved CSV includes all ${display(result.row_count)} rows.</p>` : ""}
      ${details(result)}
    </div>
  </section>`;
}

function workbench() {
  return `<div class="workbench">${sourceCard()}${toolPanel()}</div>${resultCard()}`;
}

function readingDownloads(saved) {
  const path = surveyURL() + "/readings/" + code(saved.id) + "/file/";
  const names = { "observation.png": "Observation PNG", "measurements.csv": "Measurements CSV",
    "planes.npz": "Numeric evidence", "review-sheet.pdf": "Review PDF" };
  return `<div class="attachment-list actions">${[...Object.keys(saved.attachments), "review-sheet.pdf"].map(name =>
    `<a class="button" download href="${path + code(name)}">${names[name] || attr(name)}</a>`).join("")}</div>`;
}

function savedView() {
  const surveys = state.survey.readings;
  const saved = state.saved;
  const listed = surveys.map(entry => `<button data-reading="${attr(entry.id)}" class="reading-link"
    aria-pressed="${saved?.id === entry.id}">${attr(entry.title)} <span>${attr(label(entry.decision))}</span></button>`).join("");
  if (!saved) return `<section class="card card-body"><h3>Saved readings</h3>${listed || '<p class="muted">No readings saved yet.</p>'}</section>`;
  const visual = saved.attachments["observation.png"];
  return `<div class="reading-stack">
    <section class="card card-body"><h3>Saved readings</h3>${listed}</section>
    <section class="card">
      <div class="card-title"><h2>${attr(saved.title)}</h2><div class="actions">
        <button data-action="check-attachments">Check files</button><button data-action="replay">Replay source</button></div></div>
      <div class="card-body">
        <p class="muted">${attr(saved.explanation)}</p>
        <p class="facts">Source revision ${display(saved.source_revision)} · ${attr(saved.sources.map(item => item.title).join(" / "))}</p>
        ${visual ? `<div class="saved-figure"><img id="saved-visual" alt="Saved measurement evidence"
          src="${surveyURL()}/readings/${code(saved.id)}/file/observation.png?inline=1"></div>
          <div class="point-value" id="stored-point">Click a source or wall reading to inspect its original coordinate.</div>` : ""}
        <div id="replay-proof"></div>
        ${metrics(saved.summary)}${readingDownloads(saved)}
        ${table(saved.columns, saved.rows, saved.coordinates)}${details(saved)}
        <div class="review-form">
          <h3>Review and transfer</h3>
          ${saved.decisions.map(item => `<p class="facts"><b>${attr(label(item.status))}</b> · ${attr(item.reviewer)} · ${attr(item.note)}</p>`).join("")}
          <div class="actions"><button data-action="review">Record decision</button><button class="priority" data-action="issue">Issue inspection ZIP</button></div>
        </div>
      </div>
    </section>
  </div>`;
}

function packetView() {
  const rows = state.survey.receipts;
  const current = state.receipt;
  const selection = rows.slice().reverse().map(row => `<button class="reading-link" data-receipt="${attr(row.id)}"
    aria-pressed="${current?.id === row.id}">${attr(row.reading_title)} <span>${attr(label(row.state))}</span></button>`).join("");
  const body = current ? `<section class="card receipt-view">
    <h3>${attr(current.reading_title)}</h3><span class="badge">${attr(label(current.state))}</span>
    ${metrics({ checked_members: current.matched_files, source_photos: current.confirmed_source_bytes ?? current.source_count,
       originals_included: current.originals_included })}
    <p class="facts">${attr((current.source_names || []).join(" / "))}</p>
    <p class="point-value">${attr(current.file.sha256)}</p>
    <div class="actions"><a class="button" href="${surveyURL()}/receipts/${code(current.id)}/archive" download>Download ZIP</a>
      ${current.originals_included ? '<button data-action="packet-probe">Read an original point</button>' : ""}</div>
    <div id="packet-point" class="point-value"></div>
  </section>` : "";
  return `<div class="reading-stack">
    <section class="card card-body"><div class="section-head"><h2>Inspection packets</h2></div>
      <p class="actions"><button class="priority" data-action="receive">Verify received ZIP</button>
      <button data-action="export-kit">Export field kit</button><button data-action="import-kit">Import field kit</button></p>
      ${selection || '<p class="muted">No inspection packets saved.</p>'}
    </section>${body}
  </div>`;
}

function refreshNavigation() {
  for (const button of document.querySelectorAll("[data-page]")) {
    if (button.dataset.page === state.page) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
}

function render() {
  refreshNavigation();
  if (!state.survey) {
    app.innerHTML = `<section class="card no-project"><p class="kicker">Pipe wall inspection</p>
      <h1>Inspect a pipe wall from its original images</h1>
      <p class="muted">Review station positions, measured wall support and repeat captures. Save findings with their original evidence.</p>
      <div class="actions"><button class="priority" data-action="open-demo">Open training survey</button>
      <button data-action="open-cell-demo">Cell darkening trainer</button>
      <button data-action="new-survey">New survey</button>${state.surveys.length ? '<button data-action="show-library">Show surveys</button>' : ""}</div>
    </section>`;
    return;
  }
  const contents = state.page === "saved" ? savedView() : state.page === "packets" ? packetView() : workbench();
  app.innerHTML = `<div class="workspace">${library()}<div class="view">${pageHeader()}${contents}</div></div>`;
  attachStage();
}

function getXY(event, target) {
  const frame = target.getBoundingClientRect();
  const x = Math.round((event.clientX - frame.left) / frame.width * (target.naturalWidth - 1));
  const y = Math.round((event.clientY - frame.top) / frame.height * (target.naturalHeight - 1));
  return [Math.max(0, x), Math.max(0, y)];
}

function paintStage() {
  const image = find("#source-image");
  const canvas = find("#source-canvas");
  if (!image || !canvas || !image.naturalWidth) return;
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  const context = canvas.getContext("2d");
  const kind = currentTool()?.input;
  const points = state.shownSide === "second" ? state.secondPoints : state.points;
  if (points.length) {
    context.strokeStyle = "#a6f5db";
    context.fillStyle = "#a6f5db";
    context.lineWidth = Math.max(1, canvas.width / 340);
    if (!kind?.includes("markers") && points.length > 1) {
      context.beginPath();
      context.moveTo(...points[0]);
      for (const point of points.slice(1)) context.lineTo(...point);
      if (kind === "polygon" && points.length >= 3) context.closePath();
      context.stroke();
    }
    for (const [index, [x, y]] of points.entries()) {
      context.beginPath();
      context.arc(x, y, Math.max(3, canvas.width / 170), 0, Math.PI * 2);
      context.fill();
      if (kind === "markers") {
        context.font = Math.max(13, canvas.width / 48) + "px system-ui";
        context.fillText(String(index + 1), x + 7, y - 7);
      }
    }
  }
  if (state.point?.capture_id === stageCapture()?.id && Number.isFinite(state.point.source_x)) {
    const x = state.point.source_x;
    const y = state.point.source_y;
    context.strokeStyle = "#ffd188";
    context.lineWidth = Math.max(1, canvas.width / 430);
    context.beginPath();
    context.moveTo(x - 7, y);
    context.lineTo(x + 7, y);
    context.moveTo(x, y - 7);
    context.lineTo(x, y + 7);
    context.stroke();
  }
  const count = find("#point-count");
  if (count) count.textContent = points.length ? `${points.length} points` : "";
}

async function probeSource([x, y], shot) {
  const response = await json(surveyURL() + "/captures/" + code(shot.id) + "/probe", { x, y });
  if (stageCapture()?.id !== shot.id) return;
  state.point = response.point;
  const place = find("#source-point");
  if (place) place.textContent = pointText(state.point);
  paintStage();
}

function addPoint(xy) {
  const kind = currentTool()?.input;
  const list = state.shownSide === "second" ? state.secondPoints : state.points;
  if (kind === "reference-edge" && list.length >= 2) list.shift();
  if (list.length >= 18) throw new Error("Use at most 18 marked points.");
  list.push(xy);
  clearResult();
  find("#preview-result")?.remove();
  const save = find("[data-action=save-reading]");
  if (save) save.disabled = true;
  paintStage();
}

function attachStage() {
  const source = find("#source-image");
  const overlay = find("#source-canvas");
  if (source && overlay) {
    source.addEventListener("load", paintStage);
    if (source.complete) paintStage();
    overlay.addEventListener("click", event => run(async () => {
      const xy = getXY(event, source);
      if (state.drawing && isDrawable(currentTool()?.input)) addPoint(xy);
      await probeSource(xy, stageCapture());
    }));
    overlay.addEventListener("keydown", event => {
      if (event.key !== "Enter") return;
      if (!source.naturalWidth) return;
      run(() => probeSource([Math.floor(source.naturalWidth / 2), Math.floor(source.naturalHeight / 2)], stageCapture()));
    });
  }
  const saved = find("#saved-visual");
  if (saved) {
    saved.addEventListener("click", event => run(async () => {
      const kind = state.saved.coordinates.kind;
      if (["timeline", "trace-comparison"].includes(kind)) {
        flash(kind === "timeline" ? "The timeline shows measured station intervals."
          : "Select a sample in the table to verify its two original positions.");
        return;
      }
      const xy = getXY(event, saved);
      if (kind === "cell-grid" || kind === "cell-darkening") {
        await probeCell(xy[1], xy[0]);
        return;
      }
      await probeReading(xy);
    }));
  }
  const extra = find("#options-panel");
  if (extra) extra.addEventListener("toggle", () => { stateOptions().parametersOpen = extra.open; });
}

async function probeReading([x, y]) {
  const id = state.saved.id;
  const physical = state.saved.coordinates.kind === "pipe-wall";
  const raw = physical ? { column: x, row: y } : { x, y };
  const response = await json(surveyURL() + "/readings/" + code(id) + "/probe", raw);
  const element = find("#stored-point");
  if (element) element.textContent = pointText(response.point);
}

async function probeCell(row, column) {
  const id = state.saved.id;
  const response = await json(surveyURL() + "/readings/" + code(id) + "/probe", { row, column });
  const point = response.point;
  const witness = point.witnesses.map(w =>
    `${w.capture} (${w.source_x}, ${w.source_y}) ${w.witness_mm2} mm²`).join(" / ") || "no pixel witness";
  const dark = point.darkening
    ? ` · ${point.darkening.verdict} · lower ${point.darkening.confirmed_lower_mm2} mm² · upper ${point.darkening.possible_upper_mm2} mm²`
    : "";
  const element = find("#stored-point");
  if (element) {
    element.textContent = `${point.cell} · ${display(point.station_mm)} mm · ${point.clock} · ${witness}${dark}`;
  }
}

function editPanelOptions() {
  const local = stateOptions();
  for (const el of app.querySelectorAll("[data-option]")) local[el.name] = el.value;
}

function parseSettings(text) {
  if (!text.trim()) return {};
  let options;
  try {
    options = JSON.parse(text);
  } catch {
    throw new Error("Additional settings need a JSON object.");
  }
  if (!options || typeof options !== "object" || Array.isArray(options)) {
    throw new Error("Additional settings need a JSON object.");
  }
  return options;
}

function readOptions() {
  editPanelOptions();
  const tool = currentTool();
  const local = stateOptions();
  const args = {};
  const stringOptions = new Set(["cell_grid_reading_id", "new_capture_id", "axial_offsets_json",
    "legacy_frames_json", "settingsJson"]);
  for (const input of tool.options) {
    const value = local[input.key] ?? input.default;
    if (value === "" || value === null || undefined === value || stringOptions.has(input.key)) continue;
    const number = Number(value);
    if (!Number.isFinite(number)) throw new Error(input.label + " must be a number.");
    if (input.key.startsWith("window.")) (args.window ||= {})[input.key.slice(7)] = number;
    else args[input.key] = number;
  }
  if (tool.input.includes("marker")) args.model = local.model || "translation";
  const draw = state.points;
  if (draw.length) {
    if (["polygon", "markers-polygon"].includes(tool.input)) {
      if (draw.length < 3) throw new Error("A region needs three or more source points.");
      args.points = draw;
    } else if (tool.input === "trace") {
      if (draw.length < 2) throw new Error("A trace needs two or more source points.");
      args.trace = draw;
    } else if (tool.input === "dimension-points") {
      args.points_reference = draw;
    } else if (tool.input === "reference-edge") {
      if (draw.length !== 2) throw new Error("Mark the two ends of the reference edge.");
      args.markers = draw;
    }
  }
  if (tool.input === "markers" && (draw.length || state.secondPoints.length)) {
    if (draw.length !== state.secondPoints.length) throw new Error("Make the same number of marks in both photos.");
    args.markers = draw.map((reference, i) => ({ reference, secondary: state.secondPoints[i] }));
  }
  if (isMulti(tool.source)) {
    if (local.axial_offsets_json) {
      const offsets = parseSettings(`{"v":${local.axial_offsets_json}}`).v;
      if (!Array.isArray(offsets) || !offsets.length) throw new Error("Axial offsets must be a JSON array of numbers.");
      args.axial_offsets_mm = offsets;
    }
    if (local.legacy_frames_json && local.legacy_frames_json.trim()) {
      const frames = parseSettings(`{"v":${local.legacy_frames_json}}`).v;
      if (!Array.isArray(frames)) throw new Error("Legacy frames must be a JSON array.");
      args.legacy_frames = frames;
    }
    if (local.forced_offset_mm !== "" && local.forced_offset_mm !== undefined && local.forced_offset_mm !== null) {
      const forced = Number(local.forced_offset_mm);
      if (!Number.isFinite(forced)) throw new Error("Forced offset must be a number.");
      args.forced_offset_mm = forced;
    }
  }
  Object.assign(args, parseSettings(local.settingsJson || ""));
  const body = { operation: tool.key, capture_ids: [state.capture], args };
  if (tool.source === "pair") {
    if (!state.second || state.capture === state.second) throw new Error("Choose two different sources.");
    body.capture_ids.push(state.second);
  }
  if (isMulti(tool.source)) {
    const ids = state.multiCaptures.length ? state.multiCaptures : shots().map(s => s.id);
    if (ids.length < 2) throw new Error("Select at least two photographs for this cell tool.");
    body.capture_ids = ids;
    if (local.cell_grid_reading_id) args.cell_grid_reading_id = local.cell_grid_reading_id;
    if (local.new_capture_id) args.new_capture_id = local.new_capture_id;
  }
  if (tool.source === "run" && local.coverage_source !== "photo") {
    body.run_id = baseShot().run_id;
    body.capture_ids = [];
  }
  return body;
}

function routeTo(next) {
  state.page = next;
  if (next === "saved" && !state.saved && state.survey?.readings.length) {
    return openReading(state.survey.readings[0].id);
  }
  render();
  return null;
}

async function reloadSurvey(id, preferred = null) {
  const packet = await json("/api/surveys/" + code(id));
  state.survey = packet.survey;
  localStorage.setItem("conduit-survey", id);
  if (!shots().some(item => item.id === state.capture) || preferred) {
    const current = preferred || shots().find(item => item.geometry.title.includes("sleeve crown"))?.id || shots()[0]?.id || null;
    resetSource(current);
  }
}

async function refreshLibrary() {
  state.surveys = (await json("/api/surveys")).surveys;
}

async function startDemo() {
  const result = await json("/api/demo", {});
  await refreshLibrary();
  state.capture = null;
  state.saved = null;
  state.receipt = null;
  await reloadSurvey(result.survey.id);
  await routeTo("workbench");
}

async function startCellDemo() {
  const result = await json("/api/cell-demo", {});
  await refreshLibrary();
  state.capture = null;
  state.saved = null;
  state.receipt = null;
  state.multiCaptures = [];
  await reloadSurvey(result.survey.id);
  state.tool = "cell-grid-builder";
  // The builder registers historical witnesses only; the repeat photograph belongs to the darkening tool.
  const firstRunId = result.survey.runs?.[0]?.id;
  state.multiCaptures = shots()
    .filter(s => !firstRunId || s.run_id === firstRunId)
    .map(s => s.id);
  await routeTo("workbench");
}

async function preview() {
  const body = readOptions();
  state.busy = true;
  render();
  try {
    const first = json(surveyURL() + "/preview", body);
    const second = request(surveyURL() + "/preview-image", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    }).then(response => response.blob());
    const [result, image] = await Promise.all([first, second]);
    clearResult();
    state.result = result;
    state.url = URL.createObjectURL(image);
  } finally {
    state.busy = false;
    render();
  }
}

async function openReading(id) {
  state.saved = (await json(surveyURL() + "/readings/" + code(id))).reading;
  state.page = "saved";
  render();
}

async function openReceipt(id) {
  state.receipt = (await json(surveyURL() + "/receipts/" + code(id))).receipt;
  state.page = "packets";
  render();
}

function form(title, content, submitLabel, action) {
  dialogue.innerHTML = `<h2 id="dialog-title">${attr(title)}</h2><form>${content}
    <div class="actions"><button type="button" data-action="cancel-dialog">Cancel</button>
    <button class="priority" type="submit">${attr(submitLabel)}</button></div></form>`;
  const entry = find("form", dialogue);
  entry.addEventListener("submit", event => {
    event.preventDefault();
    const button = find("button[type=submit]", entry);
    button.disabled = true;
    run(async () => {
      try {
        await action(new FormData(entry));
        dialogue.close();
      } finally {
        button.disabled = false;
      }
    });
  });
  dialogue.showModal();
}

const noteControl = (name, title, value = "") =>
  `<label><span class="label">${attr(title)}</span><textarea name="${attr(name)}">${attr(value)}</textarea></label>`;

function origin() {
  return new Date().toISOString();
}

function makeSurvey() {
  const html = fieldHtml("title", "Survey name", "", "required") +
    fieldHtml("asset_code", "Pipe identifier", "", "required") +
    `<div class="grid">${fieldHtml("length_mm", "Length · mm", "", 'type="number" min="100" required')}
    ${fieldHtml("diameter_mm", "Inner diameter · mm", "", 'type="number" min="8" step="any" required')}</div>` +
    fieldHtml("datum", "Station datum", "", "required") + fieldHtml("operator", "Inspector");
  form("New survey", html, "Create survey", async data => {
    const result = await json("/api/surveys", Object.fromEntries(data));
    await refreshLibrary();
    state.saved = null;
    state.receipt = null;
    await reloadSurvey(result.survey.id);
    await routeTo("workbench");
  });
}

function makeRun() {
  const html = fieldHtml("title", "Run name", "", "required") + fieldHtml("started_at", "Start time with timezone", origin(), "required") +
    '<label><span class="label">Inspection direction</span><select name="direction"><option value="with-station">Increasing station</option><option value="against-station">Decreasing station</option><option value="stationary">Stationary</option></select></label>' +
    fieldHtml("access", "Access point");
  form("Add inspection run", html, "Create run", async data => {
    const body = { ...Object.fromEntries(data), revision: state.survey.revision };
    await json(surveyURL() + "/runs", body);
    await reloadSurvey(state.survey.id);
    render();
  });
}

function addPhoto() {
  const html = `<label><span class="label">Inspection run</span><select name="run_id">${selectEntries(state.survey.runs, baseShot()?.run_id)}</select></label>` +
    fieldHtml("title", "Capture name", "", "required") +
    fieldHtml("captured_at", "Capture time with timezone", origin(), "required") +
    `<div class="grid">${fieldHtml("station_mm", "Centre station · mm", "", 'type="number" step="any" required')}
    ${fieldHtml("axial_span_mm", "Axial span · mm", "", 'type="number" step="any" required')}
    ${fieldHtml("clock_deg", "Centre clock · degrees", "0", 'type="number" step="any" required')}
    ${fieldHtml("arc_deg", "Visible arc · degrees", "120", 'type="number" step="any" required')}</div>` +
    '<label><span class="label">Capture role</span><select name="role"><option value="wall">Wall scan</option><option value="reference">Optical reference</option><option value="detail">Close detail</option></select></label>' +
    '<label><input type="checkbox" name="reverse_axial"> Image columns run toward the datum</label>' +
    '<label><input type="checkbox" name="reverse_clock"> Image rows run counterclockwise</label>' +
    fieldHtml("lighting", "Lighting label") +
    '<label><span class="label">Original photograph</span><input name="photo" type="file" accept="image/png,image/jpeg,image/webp,image/tiff" required></label>' +
    '<label><span class="label">Independent support mask (optional)</span><input name="support" type="file" accept="image/png,image/tiff"></label>';
  form("Import original photo", html, "Keep source", async data => {
    const fields = Object.fromEntries(data);
    const { run_id, photo, support } = fields;
    delete fields.run_id; delete fields.photo; delete fields.support;
    fields.reverse_axial = data.has("reverse_axial");
    fields.reverse_clock = data.has("reverse_clock");
    fields.revision = state.survey.revision;
    const response = await upload(surveyURL() + "/runs/" + code(run_id) + "/captures", fields, { photo, support });
    await reloadSurvey(state.survey.id, response.capture.id);
    await routeTo("workbench");
    flash("Original photograph saved.");
  });
}

function markPoint() {
  if (!state.point || state.point.capture_id !== stageCapture()?.id) {
    throw new Error("Click a source position first.");
  }
  const value = state.point;
  const html = fieldHtml("title", "Point name", "", "required") +
    '<label><span class="label">Category</span><select name="category"><option>observation</option><option>joint</option><option>scale</option><option>surface</option><option>anchor</option></select></label>' +
    noteControl("note", "Evidence note");
  form("Mark source point", html, "Save point", async data => {
    const shot = state.point.capture_id;
    await json(surveyURL() + "/captures/" + code(shot) + "/markers", {
      ...Object.fromEntries(data), x: value.source_x, y: value.source_y, revision: state.survey.revision,
    });
    await reloadSurvey(state.survey.id);
    flash("Original source position saved.");
  });
}

function saveReading() {
  const args = readOptions();
  form("Save measurement", fieldHtml("title", "Reading name", state.result.title, "required"), "Save reading", async values => {
    const fields = { ...args, title: values.get("title"), revision: state.survey.revision };
    const result = await json(surveyURL() + "/readings", fields);
    await reloadSurvey(state.survey.id);
    await openReading(result.reading.id);
  });
}

function review() {
  const html = '<label><span class="label">Decision</span><select name="status"><option value="confirmed">Confirmed</option><option value="needs-revisit">Needs revisit</option><option value="excluded">Excluded</option></select></label>' +
    fieldHtml("reviewer", "Reviewer", "", "required") + noteControl("note", "Note");
  form("Record a review decision", html, "Record decision", async data => {
    const key = state.saved.id;
    await json(surveyURL() + "/readings/" + code(key) + "/decisions", {
      ...Object.fromEntries(data), revision: state.survey.revision,
    });
    await reloadSurvey(state.survey.id);
    await openReading(key);
  });
}

function issue() {
  const html = '<label><input type="checkbox" name="originals" checked> Include original photos and support masks</label>';
  form("Issue inspection ZIP", html, "Issue packet", async data => {
    const key = state.saved.id;
    const result = await json(surveyURL() + "/readings/" + code(key) + "/issue",
      { include_originals: data.has("originals"), revision: state.survey.revision });
    await reloadSurvey(state.survey.id);
    await openReceipt(result.receipt.id);
  });
}

function receive() {
  form("Verify a received ZIP",
    '<label><span class="label">Inspection ZIP</span><input name="archive" type="file" accept=".zip" required></label>',
    "Verify and keep", async data => {
      const result = await upload(surveyURL() + "/receive", { revision: state.survey.revision },
        { archive: data.get("archive") });
      await reloadSurvey(state.survey.id);
      await openReceipt(result.receipt.id);
    });
}

function packetProbe() {
  const fields = fieldHtml("source_index", "Source number", "1", 'type="number" min="1" required') +
    fieldHtml("x", "Detector column", "0", 'type="number" min="0" required') +
    fieldHtml("y", "Detector row", "0", 'type="number" min="0" required');
  form("Read original in packet", fields, "Read point", async data => {
    const result = await json(surveyURL() + "/receipts/" + code(state.receipt.id) + "/probe", Object.fromEntries(data));
    find("#packet-point").textContent = pointText(result.point);
  });
}

async function replay() {
  const proof = await json(surveyURL() + "/readings/" + code(state.saved.id) + "/replay");
  const element = find("#replay-proof");
  element.className = "status-proof";
  element.textContent = proof.matched
    ? `Replayed original evidence matches the saved reading from revision ${proof.source_revision}.`
    : "The current replay does not match every archived result.";
}

async function checkAttachments() {
  const checks = await json(surveyURL() + "/readings/" + code(state.saved.id) + "/check-attachments");
  const result = find("#replay-proof");
  result.className = "status-proof";
  result.textContent = checks.verified
    ? `All ${checks.attachments.length} saved files matched their retained shape, rows or checksum.`
    : "One or more files differ from the reading record.";
}

async function runDossier() {
  const path = surveyURL() + "/runs/" + code(baseShot().run_id) + "/dossier";
  const result = await json(path);
  dialogue.innerHTML = `<h2 id="dialog-title">${attr(result.run.title)}</h2>
    <p class="facts">${attr(result.survey.datum)} · ${attr(result.run.direction)}</p>
    ${metrics(result.summary)}
    ${result.warnings.map(text => `<p class="facts">${attr(text)}</p>`).join("")}
    <details><summary>Source readings</summary>${result.source_rows.length ?
      table(Object.keys(result.source_rows[0]), result.source_rows) : ""}</details>
    <p class="actions"><a class="button" href="${path}?format=pdf" download>Download PDF</a>
      <a class="button" href="${path}?format=csv" download>Source CSV</a>
      <button data-action="cancel-dialog">Close</button></p>`;
  dialogue.showModal();
}

function exportKit() {
  const list = state.survey.runs.map(run => `<label><input type="checkbox" name="run" value="${attr(run.id)}" checked>
      ${attr(run.title)}</label>`).join("");
  form("Export original photos", list || "<p>Create a run to export its original photographs.</p>", "Download field kit", async data => {
    const response = await request(surveyURL() + "/field-kit", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run_ids: data.getAll("run") }),
    });
    const blob = await response.blob();
    const href = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = href; link.download = "conduit-field-kit.zip"; link.click();
    setTimeout(() => URL.revokeObjectURL(href), 1500);
  });
}

function importKit() {
  form("Import a field kit",
    '<label><span class="label">Original photograph kit</span><input name="archive" type="file" accept=".zip" required></label>',
    "Verify and open new survey", async data => {
      const result = await upload("/api/field-kits", {}, { archive: data.get("archive") });
      await refreshLibrary();
      state.saved = null; state.receipt = null;
      await reloadSurvey(result.survey.id);
      await routeTo("workbench");
      flash(`${result.check.capture_count} originals verified in the imported survey.`);
    });
}

async function lookAtSample(number) {
  const path = surveyURL() + "/readings/" + code(state.saved.id) + "/probe";
  const { point } = await json(path, { sample: number });
  const text = point.originals.map(entry => entry.native
    ? `${entry.capture} ${pointText(entry.native)}` : `${entry.capture} unseen`).join(" / ");
  const field = find("#stored-point");
  if (field) field.textContent = `Sample ${number} · ${display(point.station_mm)} mm · ${text}`;
}

function notes() {
  form("Survey notes", noteControl("notes", "Field notes", state.survey.notes), "Save notes", async data => {
    await json(surveyURL() + "/note", { notes: data.get("notes"), revision: state.survey.revision });
    await reloadSurvey(state.survey.id);
    flash("Survey notes saved.");
  });
}

const actions = {
  "open-demo": startDemo, "open-cell-demo": startCellDemo, "new-survey": makeSurvey, "new-run": makeRun,
  "upload-capture": addPhoto, "add-marker": markPoint, "save-reading": saveReading,
  "cancel-dialog": () => dialogue.close(), "preview": preview, "review": review,
  "issue": issue, "receive": receive, "packet-probe": packetProbe, "replay": replay,
  "notes": notes, "check-attachments": checkAttachments, "run-dossier": runDossier,
  "export-kit": exportKit, "import-kit": importKit,
  "drawing": () => { state.drawing = !state.drawing; render(); },
  "clear-points": () => { clearTrace(); clearResult(); render(); },
  "show-library": async () => { await reloadSurvey(state.surveys[0].id); render(); },
};

async function run(action) {
  try {
    await action();
  } catch (error) {
    flash(error.message, true);
  }
}

document.addEventListener("click", event => {
  const button = event.target.closest("button");
  const traceRow = event.target.closest("tr[data-sample]");
  if (traceRow && state.page === "saved") run(() => lookAtSample(Number(traceRow.dataset.sample)));
  const tableRow = event.target.closest("tr[data-points]");
  if (tableRow) {
    const point = JSON.parse(tableRow.dataset.points).map(Math.round);
    if (state.page === "saved") run(() => probeReading(point));
    else if (state.survey && stageCapture()) run(() => probeSource(point, stageCapture()));
  }
  const cellRow = event.target.closest("tr[data-cell-row]");
  if (cellRow && state.page === "saved") {
    run(() => probeCell(Number(cellRow.dataset.cellRow), Number(cellRow.dataset.cellColumn)));
  }
  if (!button) return;
  const { action, page, capture, layer, side, receipt, reading } = button.dataset;
  if (action && actions[action]) {
    run(actions[action]);
  } else if (page && state.survey) {
    run(() => routeTo(page));
  } else if (capture) {
    resetSource(capture); state.page = "workbench"; render();
  } else if (layer) {
    state.layer = layer; render();
  } else if (side) {
    state.shownSide = side; render();
  } else if (reading) {
    run(() => openReading(reading));
  } else if (receipt) {
    run(() => openReceipt(receipt));
  }
});

app.addEventListener("input", event => {
  const field = event.target;
  if (field.matches("[data-option]")) {
    stateOptions()[field.name] = field.value;
    const save = find("[data-action=save-reading]");
    if (save) save.disabled = true;
  }
});

app.addEventListener("change", event => {
  const element = event.target;
  if (element.id === "survey-choice") {
    run(async () => {
      state.saved = null; state.receipt = null;
      await reloadSurvey(element.value);
      await routeTo("workbench");
    });
  } else if (element.id === "tool-choice") {
    state.tool = element.value; clearResult(); clearTrace();
    state.multiCaptures = shots().map(s => s.id);
    render();
  } else if (element.id === "second-choice") {
    state.second = element.value; clearResult(); clearTrace(); render();
  } else if (element.dataset.multiCapture) {
    const id = element.dataset.multiCapture;
    const set = new Set(state.multiCaptures.length ? state.multiCaptures : shots().map(s => s.id));
    if (element.checked) set.add(id); else set.delete(id);
    state.multiCaptures = [...set];
    const save = find("[data-action=save-reading]");
    if (save) save.disabled = true;
  } else if (element.dataset.gridRecall !== undefined) {
    const gridId = element.value;
    if (gridId) {
      state.tool = "repeat-cell-darkening";
      state.multiCaptures = shots().map(s => s.id);
      stateOptions().cell_grid_reading_id = gridId;
      const repeatShots = shots().filter(s => s.run_id !== shots()[0]?.run_id);
      stateOptions().new_capture_id = repeatShots[0]?.id || shots()[shots().length - 1]?.id || "";
      clearResult(); clearTrace();
    }
    render();
  }
});

run(async () => {
  const [toolList] = await Promise.all([json("/api/tools"), refreshLibrary()]);
  state.tools = toolList.tools;
  const remembered = localStorage.getItem("conduit-survey");
  if (remembered && state.surveys.some(row => row.id === remembered)) {
    await reloadSurvey(remembered);
  } else if (state.surveys.length) {
    await reloadSurvey(state.surveys[0].id);
  }
  render();
});
