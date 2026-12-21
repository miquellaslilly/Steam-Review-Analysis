"use strict";

const ui = Object.fromEntries([...document.querySelectorAll("[id]")].map(node => [node.id, node]));
const buttons = [...document.querySelectorAll("[data-algorithm]")];
const statusLabel = { pending: "К проверке", accepted: "С названием", no_theme: "Без общей темы" };
const number = new Intl.NumberFormat("ru");
const percent = new Intl.NumberFormat("ru", { style: "percent", maximumFractionDigits: 2 });
const date = new Intl.DateTimeFormat("ru", { dateStyle: "medium", timeStyle: "medium" });
const state = { runs: [], token: "", current: null, clusters: [], selected: null, loading: 0, saving: false };

function runUrl(key, action = "") {
  const segments = key.split("/").map(encodeURIComponent);
  return `/api/runs/${segments.join("/")}${action ? "/" + action : ""}`;
}

async function request(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}

function showError(message = "") {
  ui.error.textContent = message;
  ui.error.hidden = !message;
}

function updateLocation() {
  if (!state.current) return;
  const query = new URLSearchParams({ run: state.current.key });
  if (state.selected !== null) query.set("cluster", state.selected);
  history.replaceState(null, "", `?${query}`);
}

function visibleClusters() {
  const filter = ui.filter.value;
  const query = ui.search.value.trim().toLowerCase();
  return state.clusters.filter(cluster => {
    const matches = !query || [String(cluster.cluster_id), cluster.accepted_name, ...cluster.keywords]
      .some(value => value && value.toLowerCase().includes(query));
    return matches && (filter === "all" || filter === cluster.status);
  });
}

function updateProgress(data) {
  const checked = state.clusters.filter(cluster => cluster.checked === "yes").length;
  ui["progress-text"].textContent = `Проверено ${number.format(checked)} из ${number.format(state.clusters.length)}`;
  ui.progress.max = Math.max(1, state.clusters.length);
  ui.progress.value = checked;
  if (data) {
    ui.noise.textContent = `${number.format(data.segments)} фраз · без группы ${number.format(data.noise_count)} (${percent.format(data.noise_fraction)})`;
  }
}

function updateList() {
  const clusters = visibleClusters();
  ui["visible-count"].textContent = number.format(clusters.length);
  const items = clusters.map(cluster => {
    const item = ui["cluster-template"].content.cloneNode(true);
    const button = item.querySelector("button");
    button.dataset.cluster = cluster.cluster_id;
    button.setAttribute("aria-current", String(cluster.cluster_id === state.selected));
    item.querySelector(".cluster-row-title").textContent = `Кластер ${cluster.cluster_id}`;
    item.querySelector(".cluster-row-size").textContent = number.format(cluster.size);
    item.querySelector(".cluster-row-label").textContent = cluster.accepted_name || statusLabel[cluster.status];
    return item;
  });
  if (!items.length) {
    const li = document.createElement("li");
    li.className = "list-empty";
    li.textContent = "По этим условиям групп нет.";
    items.push(li);
  }
  ui.clusters.replaceChildren(...items);
}

function activeCluster() {
  return state.clusters.find(row => row.cluster_id === state.selected);
}

function syncButtons() {
  const active = activeCluster();
  ui.accept.disabled = !active || state.saving || !ui.name.value.trim();
  ui["no-theme"].disabled = !active || state.saving;
  ui.reset.disabled = state.saving;
  ui.next.disabled = state.saving || !state.clusters.some(row => row.status === "pending" && row !== active);
}

function updateDetail(message = "") {
  const row = activeCluster();
  ui["cluster-content"].hidden = !row;
  ui.empty.hidden = Boolean(row);
  if (!row) {
    ui.empty.textContent = "Выберите группу для проверки.";
    return;
  }

  ui["cluster-title"].textContent = row.accepted_name
    ? `Кластер ${row.cluster_id} — ${row.accepted_name}` : `Кластер ${row.cluster_id}`;
  ui["cluster-size"].textContent = `${number.format(row.size)} фраз · ${percent.format(row.fraction)} корпуса`;
  ui["cluster-status"].textContent = statusLabel[row.status];
  ui["cluster-status"].dataset.state = row.status;

  ui.keywords.replaceChildren(...(row.keywords.length ? row.keywords : ["Ключевых слов нет"]).map(word => {
    const li = document.createElement("li");
    li.textContent = word;
    return li;
  }));
  ui.examples.replaceChildren(...row.examples.map(example => {
    const item = ui["example-template"].content.cloneNode(true);
    item.querySelector("blockquote").textContent = example.segment_text;
    item.querySelector(".source").textContent = `Игра ${example.app_id} · отзыв ${example.review_id} · фрагмент ${example.segment_id}`;
    return item;
  }));

  ui.name.value = row.accepted_name || "";
  ui["no-theme"].setAttribute("aria-pressed", String(row.status === "no_theme"));
  ui.reset.hidden = row.status === "pending";
  ui["save-message"].textContent = row.status === "no_theme"
    ? `Кластер ${row.cluster_id} отмечен как группа без общей темы.` : message;
  ui["save-error"].textContent = "";
  syncButtons();
}

function selectCluster(id) {
  if (state.saving) return;
  state.selected = id;
  updateList();
  updateDetail();
  updateLocation();
}

function selectNext() {
  const current = state.clusters.findIndex(row => row.cluster_id === state.selected);
  const order = [...state.clusters.slice(current + 1), ...state.clusters.slice(0, current)];
  const next = order.find(row => row.status === "pending");
  if (!next) return;
  if (!visibleClusters().includes(next)) {
    ui.search.value = "";
    ui.filter.value = "pending";
  }
  selectCluster(next.cluster_id);
  ui.name.focus();
}

async function loadRun(run, selected = null, resetFilters = true) {
  if (state.saving || !run) return;
  const requestId = ++state.loading;
  state.current = run;
  state.clusters = [];
  state.selected = null;
  showError();
  for (const button of buttons) {
    button.setAttribute("aria-pressed", String(button.dataset.algorithm === run.algorithm));
  }
  ui.run.replaceChildren(...state.runs.filter(item => item.algorithm === run.algorithm).map(item => {
    const option = document.createElement("option");
    option.value = item.key;
    option.textContent = date.format(new Date(item.created_at));
    option.selected = item.key === run.key;
    return option;
  }));
  if (resetFilters) {
    ui.search.value = "";
    ui.filter.value = "all";
  }
  ui.export.hidden = true;
  ui["visible-count"].textContent = "";
  ui.clusters.replaceChildren();
  ui.noise.textContent = "";
  updateProgress();
  updateDetail();
  ui.empty.textContent = "Загрузка кластеров…";
  try {
    const data = await request(runUrl(run.key));
    if (requestId !== state.loading) return;
    state.clusters = data.clusters.sort((a, b) => b.size - a.size || a.cluster_id - b.cluster_id);
    state.selected = state.clusters.find(row => row.cluster_id === selected)?.cluster_id
      ?? state.clusters.find(row => row.status === "pending")?.cluster_id
      ?? state.clusters[0]?.cluster_id ?? null;
    ui.export.href = runUrl(run.key, "export.csv");
    ui.export.hidden = false;
    updateProgress(data);
    updateList();
    updateDetail();
    updateLocation();
  } catch (error) {
    if (requestId !== state.loading) return;
    showError(error.message);
    ui.empty.textContent = "Выберите прогон и повторите загрузку.";
  }
}

async function saveDecision(status) {
  const row = activeCluster();
  if (!row || state.saving) return;
  if (status === "no_theme" && row.status === "no_theme") return;
  ui["save-error"].textContent = "";
  ui["save-message"].textContent = "Сохранение…";
  state.saving = true;
  ui.run.disabled = true;
  for (const button of buttons) button.disabled = true;
  syncButtons();
  try {
    const result = await request(runUrl(state.current.key, "decisions"), {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Review-Token": state.token },
      body: JSON.stringify({
        cluster_id: row.cluster_id,
        revision: row.revision,
        status,
        accepted_name: status === "accepted" ? ui.name.value.trim() : null,
      }),
    });
    Object.assign(row, result);
    updateProgress();
    updateList();
    updateDetail(status === "pending" ? "Кластер возвращён на проверку." : "Название сохранено.");
  } catch (error) {
    ui["save-message"].textContent = "";
    ui["save-error"].textContent = `Не удалось сохранить решение. ${error.message}`;
  } finally {
    state.saving = false;
    ui.run.disabled = false;
    for (const button of buttons) {
      button.disabled = !state.runs.some(run => run.algorithm === button.dataset.algorithm);
    }
    syncButtons();
  }
}

ui.clusters.addEventListener("click", event => {
  const button = event.target.closest("[data-cluster]");
  if (button) selectCluster(Number(button.dataset.cluster));
});
ui.search.addEventListener("input", updateList);
ui.filter.addEventListener("change", updateList);
ui.run.addEventListener("change", () => loadRun(state.runs.find(run => run.key === ui.run.value)));
ui.name.addEventListener("input", syncButtons);
ui.decision.addEventListener("submit", event => {
  event.preventDefault();
  if (ui.name.value.trim()) saveDecision("accepted");
});
ui["no-theme"].addEventListener("click", () => saveDecision("no_theme"));
ui.reset.addEventListener("click", () => saveDecision("pending"));
ui.next.addEventListener("click", selectNext);
for (const button of buttons) {
  button.addEventListener("click", () => {
    if (button.dataset.algorithm !== state.current?.algorithm) {
      loadRun(state.runs.find(run => run.algorithm === button.dataset.algorithm));
    }
  });
}

async function start() {
  try {
    const { runs, token } = await request("/api/runs");
    state.runs = runs;
    state.token = token;
    for (const button of buttons) {
      button.disabled = !runs.some(run => run.algorithm === button.dataset.algorithm);
    }
    const query = new URLSearchParams(location.search);
    const run = runs.find(entry => entry.key === query.get("run")) || runs[0];
    const raw = query.get("cluster");
    await loadRun(run, raw === null ? null : Number(raw));
  } catch (error) {
    showError(error.message);
    ui.empty.textContent = "Загрузить интерфейс не удалось.";
  }
}
start();
