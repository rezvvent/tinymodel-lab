const byId = (id) => document.getElementById(id);
const views = ["profile", "benchmark", "export"];
const state = {
  view: "profile", models: [], model: null, profile: null, busy: null,
  reports: new Map(), exported: null,
};
const deviceNames = { cpu: "CPU", mps: "Apple MPS", cuda: "CUDA" };
const escape = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
})[char]);
const integer = new Intl.NumberFormat("en-US");
const decimal = (n, digits) => Number(n).toLocaleString("en-US", {
  minimumFractionDigits: digits, maximumFractionDigits: digits,
});
const taskName = (task) => task.replaceAll("_", " ").replace(/^./, (char) => char.toUpperCase());
const fact = (name, value) => `<div><dt>${escape(name)}</dt><dd>${value}</dd></div>`;
const empty = (message) => `<p class="empty">${escape(message)}</p>`;
const smallValue = (n, unit, digits) => `${decimal(n, digits)} <span class="unit">${unit}</span>`;
const memory = (mib) => mib >= 1 ? smallValue(mib, "MiB", 2) : smallValue(mib * 1024, "KiB", 1);
const shape = (dimensions) => `<code>${dimensions.map(integer.format).join(" × ")}</code>`;

function notice(id, message = "", kind = "", retry) {
  const element = byId(id);
  element.textContent = message;
  element.hidden = !message;
  element.dataset.state = kind;
  if (retry) {
    const button = document.createElement("button");
    button.className = "text-button";
    button.type = "button";
    button.textContent = "Retry";
    button.onclick = retry;
    element.append(" ", button);
  }
}

async function request(path, data) {
  let response;
  try {
    response = await fetch(`/api/${path}`, data && {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data),
    });
  } catch {
    throw new Error("Could not reach the local lab. Check that the server is running.");
  }
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(typeof payload.detail === "string" ? payload.detail : "The lab could not complete this request.");
  }
  return response;
}

function inputSettings() {
  return {
    model_id: state.model.model_id,
    batch_size: byId("batch").valueAsNumber,
    seed: byId("seed").valueAsNumber,
  };
}

function controls() {
  const disabled = !state.model || Boolean(state.busy);
  for (const id of ["input-settings", "model-select", "quick-benchmark", "benchmark-settings", "export-settings"]) {
    byId(id).disabled = disabled;
  }
  for (const button of byId("model-list").querySelectorAll("button")) button.disabled = disabled;
  byId("device").disabled = disabled || byId("mode").value === "compare";
  byId("run-benchmark").textContent = state.busy === "benchmark" ? "Running…" : "Run benchmark";
  byId("run-export").textContent = state.busy === "export" ? "Exporting…" : "Validate and export";
  for (const view of views) byId(`${view}-view`).setAttribute("aria-busy", String(state.busy === view));
}

function navigate() {
  const hash = location.hash.slice(1);
  if (hash === "workspace") return;
  const view = views.includes(hash) ? hash : "profile";
  const changed = state.view !== view;
  state.view = view;
  for (const name of views) {
    byId(`${name}-view`).hidden = name !== view;
    const link = document.querySelector(`.tabs a[href="#${name}"]`);
    if (name === view) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  byId("quick-benchmark").hidden = view !== "profile";
  if (changed) byId("workspace").focus({ preventScroll: true });
  if (view === "profile" && state.model && !state.profile && !state.busy) void profileModel();
}

function selectModel(id) {
  const model = state.models.find((item) => item.model_id === id);
  if (!model || state.busy) return;
  state.model = model;
  state.profile = null;
  byId("model-title").textContent = model.name;
  byId("model-description").textContent = model.description;
  byId("model-select").value = id;
  byId("layer-filter").value = "";
  for (const button of byId("model-list").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.model === id));
  }
  document.title = `${model.name} · TinyModel Lab`;
  notice("connection");
  notice("run-status");
  notice("export-status");
  controls();
  renderProfile();
  renderBenchmark();
  renderExport();
  if (state.view === "profile") void profileModel();
}

function renderProfile() {
  const profile = state.profile;
  const model = state.model;
  const units = profile ? [
    ["Parameters", integer.format(profile.total_parameters)],
    ["Estimated MACs", integer.format(profile.estimated_macs)],
    ["Model tensors", memory(profile.total_size_mb)],
    ["Sparsity", `${decimal(profile.global_sparsity * 100, 1)}%`],
  ] : ["Parameters", "Estimated MACs", "Model tensors", "Sparsity"].map((label) => [label, "&ndash;"]);
  byId("profile-metrics").innerHTML = units.map(([label, value]) =>
    `<div><dt>${label}</dt><dd class="${profile ? "" : "missing"}">${value}</dd></div>`).join("");

  if (model) {
    const settings = inputSettings();
    byId("profile-input").innerHTML = [
      fact("Model ID", `<code>${escape(model.model_id)}</code>`),
      fact("Input shape", shape([settings.batch_size, ...model.input_shape])),
      fact("Input type", model.task === "text_classification" ? "int64" : "float32"),
      fact("Weight seed", integer.format(settings.seed)),
      fact("MAC coverage", "Conv2d and Linear"),
    ].join("");
  }

  const ranked = profile ? profile.layers.map((layer, index) => ({ layer, index }))
    .filter(({ layer }) => layer.macs > 0).sort((a, b) => b.layer.macs - a.layer.macs).slice(0, 3) : [];
  byId("compute").innerHTML = ranked.length ? `<ol class="compute-list" aria-label="Top layers by compute share">${ranked.map(({ layer, index }) => {
    const share = 100 * layer.macs / profile.estimated_macs;
    return `<li><button type="button" class="compute-link" data-layer="${index}">
      <span class="compute-label"><span><code>${escape(layer.name)}</code> <span class="muted small">${escape(layer.class_name)}</span></span>
      <span class="number">${decimal(share, 1)}%</span></span>
      <span class="track" aria-hidden="true"><i style="width:${share}%"></i></span>
    </button></li>`;
  }).join("")}</ol><div class="scale muted small" aria-hidden="true"><span>0%</span><span>50%</span><span>100%</span></div>`
    : empty(profile ? "No Conv2d or Linear operations recorded." : "Layer compute appears after profiling.");
  byId("layer-filter").disabled = !profile;
  renderLayers();
}

function renderLayers() {
  const layers = state.profile?.layers ?? [];
  const query = byId("layer-filter").value.trim().toLowerCase();
  const matches = layers.map((layer, index) => ({ layer, index }))
    .filter(({ layer }) => `${layer.name} ${layer.class_name}`.toLowerCase().includes(query));
  byId("layer-count").textContent = state.profile
    ? `${integer.format(matches.length)}${query ? ` of ${integer.format(layers.length)}` : ""} layers with parameters`
    : "";
  byId("layers").innerHTML = matches.map(({ layer, index }) => `<tr id="layer-${index}" role="row" tabindex="-1">
    <th scope="row" role="rowheader"><code>${escape(layer.name)}</code><span class="layer-type">${escape(layer.class_name)}</span></th>
    <td role="cell" data-label="Output shape">${layer.output_shape ? shape(layer.output_shape) : '<span class="muted">&ndash;</span>'}</td>
    <td role="cell" class="number" data-label="Parameters">${integer.format(layer.parameters_count)}</td>
    <td role="cell" class="number" data-label="MACs">${integer.format(layer.macs)}</td>
    <td role="cell" class="number" data-label="Sparsity">${decimal(layer.sparsity * 100, 1)}%</td>
  </tr>`).join("") || `<tr><td colspan="5">${empty(state.profile ? "No layers match this filter." : "Layer measurements appear after profiling.")}</td></tr>`;
}

async function profileModel() {
  if (!state.model || state.busy || !byId("input-form").reportValidity()) return;
  const settings = inputSettings();
  state.busy = "profile";
  controls();
  notice("connection", "Profiling the selected model…");
  try {
    state.profile = await (await request("profile", settings)).json();
    renderProfile();
    notice("connection");
  } catch (error) {
    notice("connection", error.message, "error", profileModel);
  } finally {
    state.busy = null;
    controls();
  }
}

function runType() {
  const compare = byId("mode").value === "compare";
  if (compare) byId("device").value = "cpu";
  byId("device-hint").textContent = compare
    ? "Runtime comparisons use CPU and the same input tensor."
    : "PyTorch uses the selected device.";
  controls();
}

function renderBenchmark() {
  const target = byId("benchmark-results");
  const result = state.reports.get(state.model?.model_id);
  if (!result) {
    target.innerHTML = `<section class="panel"><div class="panel-head"><h2>Latency</h2></div>${empty("Run a benchmark to measure model latency and throughput.")}</section>`;
    return;
  }
  const rows = [["PyTorch", result.pytorch], ...(result.onnx ? [["ONNX Runtime", result.onnx]] : [])];
  const maximum = Math.max(...rows.map(([, item]) => item.latency_p95_ms), 0.001);
  const magnitude = 10 ** Math.floor(Math.log10(maximum));
  const limit = Math.ceil(maximum / magnitude + 0.001) * magnitude;
  const axisDigits = Math.max(0, Math.min(4, -Math.floor(Math.log10(limit / 2)) + 1));
  const settings = result.settings;
  const benchmarks = [
    ["Median latency", "latency_p50_ms", "ms", 3], ["p90 latency", "latency_p90_ms", "ms", 3],
    ["p95 latency", "latency_p95_ms", "ms", 3], ["p99 latency", "latency_p99_ms", "ms", 3],
    ["Throughput", "throughput_samples_per_sec", "samples/s", 1], ["Memory", "peak_memory_mb", "MiB", 2],
  ];
  const comparable = result.comparison?.fair_comparison;
  const speedup = result.comparison?.speedup_ratio;
  const ratio = result.onnx && result.pytorch.latency_p50_ms > 0 && result.onnx.latency_p50_ms > 0 ? speedup : null;
  const compared = comparable && ratio ? `ONNX Runtime p50 is ${decimal(1 / ratio, 2)}× the PyTorch p50.` : "";
  const parity = result.parity ? `<p class="small result-context ${result.parity.verified ? "parity-pass" : "parity-fail"}">
    ${result.parity.verified ? "ONNX parity passed" : "ONNX parity outside tolerance"} · max absolute error ${Number(result.parity.max_absolute_error).toExponential(2)}
  </p>` : "";
  const warning = result.onnx_error || (result.comparison && !comparable ? result.comparison.discrepancy_warnings.join(" ") : "");
  target.innerHTML = `${warning ? `<p class="notice" data-state="partial" role="status">${escape(warning)}</p>` : ""}
    <div class="benchmark-grid">
      <section class="panel" aria-labelledby="median-title"><div class="panel-head"><h2 id="median-title">PyTorch median latency</h2></div>
        <p class="readout value">${smallValue(result.pytorch.latency_p50_ms, "ms", 3)}</p>
        ${compared ? `<p>${escape(compared)}</p>` : ""}
        <p class="muted small result-context">${deviceNames[settings.device]} · batch ${integer.format(settings.batch_size)} · seed ${integer.format(settings.seed)}</p>
        <p class="muted small">${integer.format(settings.warmup)} warm-up / ${integer.format(settings.runs)} timed runs</p>${parity}
      </section>
      <section class="panel" aria-labelledby="latency-title"><div class="panel-head"><h2 id="latency-title">Latency range</h2></div>
        <div class="key muted small"><span><i aria-hidden="true"></i>Median (p50)</span><span><i class="tail" aria-hidden="true"></i>Tail (p95)</span></div>
        <ol class="latency-lanes">${rows.map(([name, item]) => `<li>
          <div class="lane-heading"><span>${name}</span><span class="number small">${decimal(item.latency_p50_ms, 3)} / ${decimal(item.latency_p95_ms, 3)} ms</span></div>
          <span class="latency-track ${item.model_type === "onnx" ? "onnx" : ""}" aria-hidden="true">
            <i class="tail" style="width:${100 * item.latency_p95_ms / limit}%"></i><i style="width:${100 * item.latency_p50_ms / limit}%"></i>
          </span></li>`).join("")}</ol>
        <div class="scale muted small" aria-hidden="true"><span>0</span><span>${decimal(limit / 2, axisDigits)}</span><span>${decimal(limit, axisDigits)} ms</span></div>
      </section>
    </div>
    <section aria-labelledby="measurements-title">
      <div class="section-head"><h2 id="measurements-title">Measurements</h2><button class="button" id="report-json" type="button">Download JSON</button></div>
      <table><thead><tr><th scope="col">Metric</th>${rows.map(([name]) => `<th scope="col" class="number">${name}</th>`).join("")}</tr></thead>
      <tbody>${benchmarks.map(([label, key, unit, digits]) => `<tr><th scope="row">${label}</th>${rows.map(([, item]) =>
        `<td class="number">${smallValue(item[key], unit, digits)}</td>`).join("")}</tr>`).join("")}</tbody></table>
      <p class="muted small result-context">${settings.device === "cuda" ? "Memory is peak CUDA allocation." : "Memory is process RSS observed around the run."}</p>
    </section>`;
}

async function measure(event) {
  event.preventDefault();
  if (!state.model || state.busy || !byId("input-form").reportValidity()) return;
  const settings = {
    ...inputSettings(), mode: byId("mode").value, device: byId("device").value,
    warmup: byId("warmup").valueAsNumber, runs: byId("runs").valueAsNumber,
  };
  state.busy = "benchmark";
  controls();
  notice("run-status", settings.mode === "compare" ? "Measuring PyTorch and ONNX Runtime…" : "Measuring PyTorch…");
  try {
    const result = await (await request("benchmark", settings)).json();
    state.reports.set(settings.model_id, result);
    renderBenchmark();
    notice("run-status", result.onnx_error ? "PyTorch run complete." : "Benchmark complete.", "success");
    if (state.view === "benchmark" && window.matchMedia("(max-width: 640px)").matches) {
      const options = byId("benchmark-options");
      if (options.contains(document.activeElement)) options.querySelector("summary").focus();
      options.open = false;
    }
  } catch (error) {
    notice("run-status", error.message, "error");
  } finally {
    state.busy = null;
    controls();
    if (state.view === "profile" && !state.profile) void profileModel();
  }
}

function renderExport() {
  const target = byId("export-result");
  const exported = state.exported;
  if (!exported || exported.settings.model_id !== state.model?.model_id) {
    target.innerHTML = empty("Validate an export to see graph information and download the .onnx file.");
    return;
  }
  const { settings, nodes, size, verified, maxError, url } = exported;
  const rows = [
    fact("Opset", integer.format(settings.opset)), fact("Graph nodes", integer.format(nodes)),
    fact("Batch", settings.dynamic_batch ? `Dynamic · checked at ${integer.format(settings.batch_size)}` : integer.format(settings.batch_size)),
    fact("Weight seed", integer.format(settings.seed)),
    fact("File size", memory(size / 1024 ** 2)),
    fact("Max absolute error", Number(maxError).toExponential(2)),
    fact("Parity", `<strong class="${verified ? "parity-pass" : "parity-fail"}">${verified ? "Passed" : "Outside tolerance"}</strong>`),
  ];
  target.innerHTML = `<dl class="fact-list">${rows.join("")}</dl><a class="button export-link" href="${escape(url)}" download="${escape(settings.model_id)}.onnx">Download ONNX</a>`;
}

async function exportModel(event) {
  event.preventDefault();
  if (!state.model || state.busy || !byId("input-form").reportValidity()) return;
  const settings = { ...inputSettings(), opset: Number(byId("opset").value), dynamic_batch: byId("dynamic").checked };
  state.busy = "export";
  controls();
  notice("export-status", "Exporting the graph and checking its output…");
  try {
    const response = await request("export", settings);
    const blob = await response.blob();
    if (state.exported) URL.revokeObjectURL(state.exported.url);
    state.exported = {
      settings, url: URL.createObjectURL(blob), size: blob.size,
      nodes: Number(response.headers.get("X-ONNX-Nodes")),
      verified: response.headers.get("X-ONNX-Verified") === "true",
      maxError: Number(response.headers.get("X-ONNX-Max-Error")),
    };
    renderExport();
    notice("export-status", state.exported.verified ? "Export validated and ready to download." : "The artifact is ready. Review the parity result before use.",
      state.exported.verified ? "success" : "partial");
  } catch (error) {
    notice("export-status", error.message, "error");
  } finally {
    state.busy = null;
    controls();
    if (state.view === "profile" && !state.profile) void profileModel();
  }
}

async function initialize() {
  notice("connection", "Loading registered models…");
  try {
    const { models, devices, hardware } = await (await request("workbench")).json();
    state.models = models;
    byId("host").textContent = `${hardware.os_name} · ${hardware.machine} · ${integer.format(hardware.cpu_count_physical)} cores`;
    byId("hardware").innerHTML = [
      fact("PyTorch", escape(hardware.torch_version)), fact("ONNX Runtime", escape(hardware.onnxruntime_version || "–")),
      fact("CPU threads", integer.format(hardware.torch_num_threads)), fact("Devices", devices.map((device) => deviceNames[device]).join(", ")),
    ].join("");
    byId("model-list").innerHTML = models.map((model) => `<button class="model-button" type="button" data-model="${escape(model.model_id)}" aria-pressed="false">
      <strong>${escape(model.name)}</strong><small>${escape(taskName(model.task))}</small></button>`).join("");
    byId("model-select").innerHTML = models.map((model) => `<option value="${escape(model.model_id)}">${escape(model.name)}</option>`).join("");
    byId("device").innerHTML = devices.map((device) => `<option value="${device}">${deviceNames[device]}</option>`).join("");
    if (models.length) selectModel(models.find((model) => model.model_id === "tiny_convnet")?.model_id ?? models[0].model_id);
    else notice("connection", "The model registry is empty.");
  } catch (error) {
    notice("connection", error.message, "error", initialize);
  }
}

window.addEventListener("hashchange", navigate);
byId("model-list").addEventListener("click", (event) => {
  const button = event.target.closest("button[data-model]");
  if (button && button.dataset.model !== state.model?.model_id) selectModel(button.dataset.model);
});
byId("model-select").addEventListener("change", (event) => selectModel(event.target.value));
byId("layer-filter").addEventListener("input", renderLayers);
byId("compute").addEventListener("click", (event) => {
  const button = event.target.closest("button[data-layer]");
  if (!button) return;
  byId("layer-filter").value = "";
  renderLayers();
  const row = byId(`layer-${button.dataset.layer}`);
  row.focus({ preventScroll: true });
  row.scrollIntoView({ block: "center" });
});
byId("input-form").addEventListener("submit", (event) => event.preventDefault());
byId("input-form").addEventListener("change", () => {
  if (!byId("input-form").reportValidity()) return;
  state.profile = null;
  renderProfile();
  if (state.view === "profile") void profileModel();
});
byId("mode").addEventListener("change", runType);
byId("benchmark-form").addEventListener("submit", measure);
byId("quick-benchmark").addEventListener("click", () => {
  location.hash = "benchmark";
  navigate();
  byId("benchmark-options").open = true;
  byId("benchmark-form").requestSubmit();
});
byId("export-form").addEventListener("submit", exportModel);
byId("benchmark-results").addEventListener("click", (event) => {
  if (event.target.id !== "report-json") return;
  const result = state.reports.get(state.model.model_id);
  const url = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)], { type: "application/json" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = `${state.model.model_id}-benchmark.json`;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
});

navigate();
renderProfile();
renderBenchmark();
renderExport();
void initialize();
