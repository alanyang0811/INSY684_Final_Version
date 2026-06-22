const palette = {
  blue: "#2364aa",
  teal: "#12847e",
  muted: "#64748b",
  grid: "#d8e0e8",
};

const data = window.dashboardData || {};

function numeric(value) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : 0;
}

function modelLabel(model) {
  return String(model || "unknown").replaceAll("_", " ");
}

function renderFallbackBars(elementId, rows, labelKey, valueKey) {
  const element = document.getElementById(elementId);
  if (!element) return;

  const maxValue = Math.max(...rows.map((row) => numeric(row[valueKey])), 1);
  element.innerHTML = `<div class="fallback-bars">${rows
    .map((row) => {
      const value = numeric(row[valueKey]);
      const width = Math.max((value / maxValue) * 100, 2);
      return `
        <div class="fallback-bar">
          <span>${modelLabel(row[labelKey])}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${width}%"></div></div>
          <strong>${value.toFixed(3)}</strong>
        </div>`;
    })
    .join("")}</div>`;
}

function renderPerformanceChart() {
  const rows = (data.performance || []).slice(0, 8).reverse();
  if (!rows.length) return;

  if (!window.Plotly) {
    renderFallbackBars("performance-chart", rows.reverse(), "model", "roc_auc");
    return;
  }

  Plotly.newPlot(
    "performance-chart",
    [
      {
        type: "bar",
        orientation: "h",
        name: "ROC-AUC",
        y: rows.map((row) => modelLabel(row.model)),
        x: rows.map((row) => numeric(row.roc_auc)),
        marker: { color: palette.blue },
      },
      {
        type: "bar",
        orientation: "h",
        name: "PR-AUC",
        y: rows.map((row) => modelLabel(row.model)),
        x: rows.map((row) => numeric(row.pr_auc || row.average_precision)),
        marker: { color: palette.teal },
      },
    ],
    {
      margin: { l: 140, r: 24, t: 18, b: 42 },
      barmode: "group",
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      xaxis: { rangemode: "tozero", gridcolor: palette.grid },
      yaxis: { automargin: true },
      legend: { orientation: "h", x: 0, y: -0.18 },
      font: { color: "#1f2933" },
    },
    { displayModeBar: false, responsive: true },
  );
}

function renderImportanceChart() {
  const rows = (data.featureImportance || []).slice(0, 12).reverse();
  if (!rows.length) return;

  if (!window.Plotly) {
    renderFallbackBars("importance-chart", rows.reverse(), "feature", "importance");
    return;
  }

  Plotly.newPlot(
    "importance-chart",
    [
      {
        type: "bar",
        orientation: "h",
        y: rows.map((row) => modelLabel(row.feature)),
        x: rows.map((row) => numeric(row.importance)),
        marker: { color: palette.teal },
        hovertemplate: "%{y}<br>Importance %{x:.3f}<extra></extra>",
      },
    ],
    {
      margin: { l: 190, r: 24, t: 18, b: 40 },
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      xaxis: { rangemode: "tozero", gridcolor: palette.grid },
      yaxis: { automargin: true },
      font: { color: "#1f2933" },
    },
    { displayModeBar: false, responsive: true },
  );
}

function wireFairnessFilter() {
  const filter = document.getElementById("fairness-filter");
  const table = document.getElementById("fairness-table");
  if (!filter || !table) return;

  filter.addEventListener("change", () => {
    const selected = filter.value;
    table.querySelectorAll("tbody tr").forEach((row) => {
      row.hidden = selected !== "all" && row.dataset.attribute !== selected;
    });
  });
}

renderPerformanceChart();
renderImportanceChart();
wireFairnessFilter();
