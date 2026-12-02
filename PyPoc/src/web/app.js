const form = document.querySelector("#predict-form");
const model = document.querySelector("#model");
const file = document.querySelector("#file");
const run = document.querySelector("#run");
const exportButton = document.querySelector("#export");
const exportStatus = document.querySelector("#export-status");
const statusMessage = document.querySelector("#status");
const preview = document.querySelector("#preview");
const image = document.querySelector("#image");
const filename = document.querySelector("#filename");
const overlay = document.querySelector("#overlay");
const results = document.querySelector("#results");
const resultsTitle = document.querySelector("#results-title");
const resultList = document.querySelector("#result-list");
const classificationList = document.querySelector("#classification-list");
const svgNamespace = "http://www.w3.org/2000/svg";
const renderers = { detect: renderDetection, classify: renderClassification, pose: renderPose };
const minKeypointConfidence = 0.5;

let previewUrl;
let imageReady = false;
let running = false;
let exporting = false;

async function requestJson(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : `Request failed (${response.status}).`);
  }
  return response.json();
}

function updateControls() {
  const busy = running || exporting;
  const selected = model.selectedOptions[0];
  model.disabled = busy || model.options.length < 2;
  file.disabled = running;
  run.disabled = busy || !imageReady || !Object.hasOwn(renderers, selected?.dataset.task);
  exportButton.hidden = !model.value;
  exportButton.disabled = busy || !model.value;
}

function clearResults() {
  overlay.replaceChildren();
  resultList.replaceChildren();
  classificationList.replaceChildren();
  resultList.hidden = true;
  classificationList.hidden = true;
  results.hidden = true;
}

function svgElement(tag, attributes) {
  const element = document.createElementNS(svgNamespace, tag);
  for (const [name, value] of Object.entries(attributes)) {
    element.setAttribute(name, value);
  }
  return element;
}

function renderInstances(title, instances, { width, height }, drawDetails) {
  resultsTitle.textContent = title;
  resultList.hidden = false;
  overlay.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const fontSize = Math.max(12, width / 48);

  for (const instance of instances) {
    const { class: className, confidence, box } = instance;
    const { x1, y1, x2, y2 } = box;
    const label = `${className} ${Math.round(confidence * 100)}%`;
    const rect = svgElement("rect", { x: x1, y: y1, width: x2 - x1, height: y2 - y1 });
    const text = svgElement("text", {
      x: x1 + 2,
      y: y1 > fontSize + 4 ? y1 - 4 : Math.min(height - 2, y1 + fontSize + 2),
      "font-size": fontSize,
    });
    text.textContent = label;
    overlay.append(rect);
    const detail = drawDetails?.(instance);
    overlay.append(text);

    const item = document.createElement("li");
    item.textContent = detail ? `${label} - ${detail}` : label;
    resultList.append(item);
  }

  results.hidden = instances.length === 0;
}

function renderDetection(result) {
  renderInstances("Detections", result.detections, result.image);
  statusMessage.textContent = result.count === 0
    ? "No objects detected."
    : `${result.count} ${result.count === 1 ? "detection" : "detections"}.`;
}

function renderPose(result) {
  const radius = Math.max(2, result.image.width / 240);
  renderInstances("Poses", result.poses, result.image, ({ keypoints }) => {
    const visible = keypoints.filter(({ confidence }) =>
      confidence === null || confidence >= minKeypointConfidence
    );
    for (const { x, y } of visible) {
      overlay.append(svgElement("circle", { cx: x, cy: y, r: radius }));
    }
    return `${visible.length} of ${keypoints.length} keypoints shown`;
  });
  statusMessage.textContent = result.count === 0
    ? "No poses detected."
    : `${result.count} ${result.count === 1 ? "pose" : "poses"} detected.`;
}

function renderClassification(result) {
  resultsTitle.textContent = "Top classifications";
  classificationList.hidden = false;
  for (const { class: className, confidence } of result.classifications) {
    const item = document.createElement("li");
    item.textContent = `${className} ${(confidence * 100).toFixed(1)}%`;
    classificationList.append(item);
  }
  results.hidden = result.classifications.length === 0;
  statusMessage.textContent = results.hidden ? "No class predictions returned." : "Classification complete.";
}

async function loadModels(preferredName = model.value) {
  try {
    const { models } = await requestJson("/models/details");
    model.replaceChildren(new Option("Select a model", ""));
    let firstSupported;
    for (const { name, task } of models) {
      const supported = Object.hasOwn(renderers, task);
      const option = new Option(`${name} (${task}${supported ? "" : " - export only"})`, name);
      option.dataset.task = task;
      model.add(option);
      if (supported) firstSupported ??= name;
    }

    model.value = models.some(({ name }) => name === preferredName)
      ? preferredName
      : models.find(({ task }) => task === "detect")?.name ?? firstSupported ?? models[0]?.name ?? "";
    if (!models.length) statusMessage.textContent = "No models are available.";
    document.dispatchEvent(new CustomEvent("models-loaded", { detail: models }));
  } catch (error) {
    model.replaceChildren(new Option("Models unavailable", ""));
    statusMessage.textContent = `Could not load models: ${error.message}`;
  } finally {
    updateControls();
  }
}

file.addEventListener("change", async () => {
  clearResults();
  imageReady = false;
  preview.hidden = true;
  image.removeAttribute("src");
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = undefined;
  updateControls();

  const selectedFile = file.files[0];
  if (!selectedFile) return;

  const url = URL.createObjectURL(selectedFile);
  previewUrl = url;
  image.src = url;
  try {
    await image.decode();
    if (previewUrl !== url) return;
    filename.textContent = selectedFile.name;
    preview.hidden = false;
    imageReady = true;
    if (model.value) statusMessage.textContent = "";
  } catch {
    if (previewUrl === url) statusMessage.textContent = "This image could not be previewed.";
  } finally {
    updateControls();
  }
});

model.addEventListener("change", () => {
  clearResults();
  statusMessage.textContent = "";
  exportStatus.textContent = "";
  updateControls();
});

exportButton.addEventListener("click", async () => {
  if (exportButton.disabled) return;

  const modelName = model.value;
  exporting = true;
  updateControls();
  exportStatus.textContent = `Exporting ${modelName}...`;

  try {
    const { onnx_file, reused } = await requestJson("/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_name: modelName }),
    });
    const output = `onnx-models/${onnx_file}`;
    exportStatus.textContent = reused ? `Already exported: ${output}` : `Saved: ${output}`;
  } catch (error) {
    exportStatus.textContent = `Export failed: ${error.message}`;
  } finally {
    exporting = false;
    updateControls();
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (run.disabled) return;

  const body = new FormData(form);
  running = true;
  updateControls();
  clearResults();
  statusMessage.textContent = "Running prediction...";

  try {
    const result = await requestJson("/predict", { method: "POST", body });
    if (!Object.hasOwn(renderers, result.task)) {
      throw new Error(`No renderer available for '${result.task}'.`);
    }
    renderers[result.task](result);
  } catch (error) {
    statusMessage.textContent = `Prediction failed: ${error.message}`;
  } finally {
    running = false;
    updateControls();
  }
});

document.addEventListener("refresh-models", (event) => {
  clearResults();
  exportStatus.textContent = "";
  loadModels(event.detail);
});

loadModels();
