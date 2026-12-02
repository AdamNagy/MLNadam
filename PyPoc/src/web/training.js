(() => {
  const form = document.querySelector("#training-form");
  const classifier = document.querySelector("#training-model");
  const dataset = document.querySelector("#training-dataset");
  const datasetInfo = document.querySelector("#dataset-info");
  const start = document.querySelector("#training-start");
  const refresh = document.querySelector("#training-refresh");
  const message = document.querySelector("#training-message");
  const jobSelect = document.querySelector("#training-job");
  const status = document.querySelector("#training-status");
  const progress = document.querySelector("#training-progress");
  const metrics = document.querySelector("#training-metrics");
  const logPanel = document.querySelector("#training-log-panel");
  const log = document.querySelector("#training-log");
  const publishForm = document.querySelector("#publish-form");
  const publishName = document.querySelector("#publish-name");
  const publishButton = document.querySelector("#publish-button");
  let datasets = [];
  let jobs = [];
  let pending = false;
  let timer;

  function selectedJob() {
    return jobs.find(({ id }) => id === jobSelect.value);
  }

  function updateControls() {
    const active = jobs.some(({ status }) => status === "running");
    start.disabled = pending || active || !classifier.value || !dataset.value;
    refresh.disabled = pending;
    publishButton.disabled = pending;
    jobSelect.disabled = pending || !jobs.length;
    for (const input of form.querySelectorAll("input, select")) {
      input.disabled = pending || active || (input.tagName === "SELECT" && input.options.length < 2);
    }
  }

  function renderJob() {
    const job = selectedJob();
    status.textContent = "";
    metrics.textContent = "";
    progress.hidden = true;
    publishForm.hidden = true;
    logPanel.hidden = !job;
    if (!job) return;
    status.textContent = job.error
      ? `Training failed: ${job.error}`
      : `${job.status}: ${job.epoch}/${job.request.epochs} epochs`
        + (job.published_model ? ` - Published as ${job.published_model}` : "");
    progress.hidden = false;
    progress.max = job.request.epochs;
    progress.value = job.epoch;
    if (job.top1 !== null) {
      metrics.textContent = `Validation top-1: ${(job.top1 * 100).toFixed(1)}%`
        + (job.top5 === null ? "" : ` | top-5: ${(job.top5 * 100).toFixed(1)}%`);
    }
    publishForm.hidden = job.status !== "completed" || job.published_model !== null;
  }

  async function loadLog() {
    const id = jobSelect.value;
    if (!id) {
      log.textContent = "";
      return;
    }
    const result = await requestJson(`/training/jobs/${id}/log`);
    if (jobSelect.value === id) log.textContent = result.log;
  }

  async function loadJobs(preferredId = jobSelect.value) {
    jobs = await requestJson("/training/jobs");
    jobSelect.replaceChildren();
    for (const job of jobs) {
      jobSelect.add(new Option(
        `${job.request.dataset} - ${job.created_at} (${job.status})`, job.id
      ));
    }
    if (!jobs.length) jobSelect.add(new Option("No runs yet", ""));
    jobSelect.value = jobs.some(({ id }) => id === preferredId) ? preferredId : jobs[0]?.id ?? "";
    renderJob();
    updateControls();
    await loadLog();
  }

  function schedulePoll() {
    clearTimeout(timer);
    if (jobs.some(({ status }) => status === "running")) {
      timer = setTimeout(async () => {
        try {
          await loadJobs();
          schedulePoll();
        } catch (error) {
          message.textContent = `Could not refresh training: ${error.message}. Use Refresh to retry.`;
        }
      }, 2000);
    }
  }

  function describeDataset() {
    const current = datasets.find(({ name }) => name === dataset.value);
    datasetInfo.textContent = current
      ? `${current.train_count} train, ${current.val_count} validation images; classes: ${current.classes.join(", ")}`
      : "Place images and labels.json in datasets/<name>/; then click Refresh.";
  }

  async function loadDatasets() {
    const previous = dataset.value;
    datasets = await requestJson("/datasets");
    dataset.replaceChildren(new Option("Select a dataset", ""));
    for (const entry of datasets) {
      const option = new Option(entry.error ? `${entry.name}: ${entry.error}` : entry.name, entry.name);
      option.disabled = entry.error !== null;
      dataset.add(option);
    }
    const valid = datasets.filter(({ error }) => error === null);
    dataset.value = valid.some(({ name }) => name === previous) ? previous : valid[0]?.name ?? "";
    describeDataset();
  }

  document.addEventListener("models-loaded", (event) => {
    const previous = classifier.value;
    const classifiers = event.detail.filter(({ task }) => task === "classify");
    classifier.replaceChildren(new Option("Select a classifier", ""));
    for (const { name } of classifiers) classifier.add(new Option(name, name));
    classifier.value = classifiers.some(({ name }) => name === previous) ? previous : classifiers[0]?.name ?? "";
    updateControls();
  });

  dataset.addEventListener("change", () => {
    describeDataset();
    updateControls();
  });
  classifier.addEventListener("change", updateControls);
  jobSelect.addEventListener("change", async () => {
    renderJob();
    publishName.value = "";
    try {
      await loadLog();
    } catch (error) {
      message.textContent = `Could not load training log: ${error.message}`;
    }
  });

  async function refreshData() {
    pending = true;
    updateControls();
    message.textContent = "";
    try {
      await Promise.all([loadDatasets(), loadJobs()]);
      schedulePoll();
    } catch (error) {
      message.textContent = `Could not load training data: ${error.message}. Use Refresh to retry.`;
    } finally {
      pending = false;
      updateControls();
    }
  }

  refresh.addEventListener("click", refreshData);
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (start.disabled) return;
    const body = JSON.stringify({
      model_name: classifier.value,
      dataset: dataset.value,
      epochs: Number(document.querySelector("#training-epochs").value),
      imgsz: Number(document.querySelector("#training-size").value),
      head_only: document.querySelector("#training-head").checked,
    });
    pending = true;
    updateControls();
    message.textContent = "Starting training...";
    try {
      const job = await requestJson("/training/jobs", {
        method: "POST", headers: { "Content-Type": "application/json" }, body,
      });
      await loadJobs(job.id);
      schedulePoll();
      message.textContent = "Training runs separately; prediction remains available.";
    } catch (error) {
      message.textContent = `Could not start training: ${error.message}`;
    } finally {
      pending = false;
      updateControls();
    }
  });

  publishForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (publishButton.disabled) return;
    const job = selectedJob();
    if (!job || job.status !== "completed") return;
    const body = JSON.stringify({ name: publishName.value });
    pending = true;
    updateControls();
    message.textContent = "Publishing checkpoint...";
    try {
      const published = await requestJson(`/training/jobs/${job.id}/publish`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body,
      });
      await loadJobs(job.id);
      document.dispatchEvent(new CustomEvent("refresh-models", { detail: published.published_model }));
      message.textContent = `Added ${published.published_model}. Select an image to test it.`;
    } catch (error) {
      message.textContent = `Publishing failed: ${error.message}`;
    } finally {
      pending = false;
      updateControls();
    }
  });

  refreshData();
})();
