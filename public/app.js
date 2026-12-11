(() => {
  "use strict";

  const CORE_PARAMS = [
    "temperature",
    "ph",
    "dissolved_oxygen",
    "ammonia",
    "nitrate",
    "turbidity"
  ];

  const PARAM_SLIDERS = [
    { key: "temperature", label: "Temperature (°C)", min: 14, max: 38, step: 0.5, def: 26.0, unit: "°C" },
    { key: "ph", label: "pH", min: 4.5, max: 9.5, step: 0.1, def: 7.1, unit: "—" },
    { key: "dissolved_oxygen", label: "Dissolved Oxygen (mg/L)", min: 1.0, max: 20.0, step: 0.2, def: 7.5, unit: "mg/L" },
    { key: "ammonia", label: "Ammonia NH₃ (mg/L)", min: 0.0, max: 4.0, step: 0.05, def: 0.25, unit: "mg/L" },
    { key: "nitrate", label: "Nitrate NO₃⁻ (mg/L)", min: 0.0, max: 240.0, step: 5.0, def: 60.0, unit: "mg/L" },
    { key: "turbidity", label: "Turbidity (NTU)", min: 0.0, max: 160.0, step: 2.0, def: 25.0, unit: "NTU" }
  ];

  const state = {
    snapshot: null,
    activeDatasetIdx: 0,
    activeView: "overview",
    activeParam: "dissolved_oxygen",
    simValues: Object.fromEntries(PARAM_SLIDERS.map((s) => [s.key, s.def]))
  };

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function statusClass(status) {
    const s = String(status || "").toUpperCase();
    if (s.includes("HEALTHY") || s === "NORMAL" || s.includes("LOW RISK")) return "pill-healthy";
    if (s.includes("WARNING") || s.includes("CAUTION")) return "pill-warning";
    return "pill-critical";
  }

  function statusColor(status) {
    const s = String(status || "").toUpperCase();
    if (s.includes("HEALTHY") || s === "NORMAL") return "#10b981";
    if (s.includes("WARNING")) return "#f59e0b";
    return "#ef4444";
  }

  function getActiveDataset() {
    return state.snapshot?.datasets?.[state.activeDatasetIdx] || null;
  }

  function initNavigation() {
    const navButtons = Array.from(document.querySelectorAll(".nav-btn"));
    const views = Array.from(document.querySelectorAll(".view-section"));

    function activateView(viewId) {
      state.activeView = viewId;
      for (const btn of navButtons) {
        const match = btn.dataset.view === viewId;
        btn.setAttribute("aria-current", match ? "page" : "false");
      }
      for (const sec of views) {
        sec.hidden = sec.id !== `view-${viewId}`;
      }
      renderActiveCharts();
    }

    for (const btn of navButtons) {
      btn.addEventListener("click", () => activateView(btn.dataset.view));
    }
  }

  function initTabs() {
    const tablist = document.querySelector('[role="tablist"]');
    if (!tablist) return;
    const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));
    const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));

    function selectTab(targetTab) {
      for (const tab of tabs) {
        const isSel = tab === targetTab;
        tab.setAttribute("aria-selected", String(isSel));
        tab.tabIndex = isSel ? 0 : -1;
      }
      for (const panel of panels) {
        const match = panel.getAttribute("aria-labelledby") === targetTab.id;
        if (match) {
          panel.removeAttribute("hidden");
          panel.tabIndex = 0;
        } else {
          panel.setAttribute("hidden", "until-found");
          panel.removeAttribute("tabindex");
        }
      }
    }

    for (const tab of tabs) {
      tab.addEventListener("click", () => selectTab(tab));
      tab.addEventListener("keydown", (e) => {
        const idx = tabs.indexOf(tab);
        let next = -1;
        if (e.key === "ArrowRight") next = (idx + 1) % tabs.length;
        else if (e.key === "ArrowLeft") next = (idx - 1 + tabs.length) % tabs.length;
        else if (e.key === "Home") next = 0;
        else if (e.key === "End") next = tabs.length - 1;
        if (next !== -1) {
          e.preventDefault();
          tabs[next].focus();
          selectTab(tabs[next]);
        }
      });
    }

    for (const panel of panels) {
      panel.addEventListener("beforematch", () => {
        const tabId = panel.getAttribute("aria-labelledby");
        const tab = tabs.find((t) => t.id === tabId);
        if (tab) selectTab(tab);
      });
    }
  }

  function buildSparklineSvg(values, color) {
    const clean = (values || []).filter((v) => typeof v === "number" && Number.isFinite(v));
    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", "0 0 180 38");
    svg.classList.add("sparkline-svg");
    svg.setAttribute("aria-hidden", "true");
    if (clean.length < 2) return svg;

    const min = Math.min(...clean);
    const max = Math.max(...clean);
    const span = max - min || 1;
    const pts = clean.map((v, i) => {
      const x = (i / (clean.length - 1)) * 180;
      const y = 34 - ((v - min) / span) * 28;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });

    const polyline = document.createElementNS(svgNS, "polyline");
    polyline.setAttribute("fill", "none");
    polyline.setAttribute("stroke", color);
    polyline.setAttribute("stroke-width", "2");
    polyline.setAttribute("stroke-linejoin", "round");
    polyline.setAttribute("points", pts.join(" "));
    svg.appendChild(polyline);
    return svg;
  }

  function renderHeaderAndSidebar(ds) {
    const reg = state.snapshot.registry || {};
    document.getElementById("meta-model-ver").textContent = `v${reg.model_version || "6.0"}`;
    document.getElementById("meta-ds-ver").textContent = reg.dataset_version || "v6";
    document.getElementById("meta-records").textContent = Number(reg.total_historical_records_available || ds.clean_rows).toLocaleString();

    document.getElementById("header-subtitle").textContent =
      `Monitoring ${ds.clean_rows.toLocaleString()} sanitized IoT readings · ${ds.name}`;

    const headerBadge = document.getElementById("header-status-badge");
    headerBadge.textContent = ds.health.status;
    headerBadge.className = `health-pill ${statusClass(ds.health.status)}`;

    document.getElementById("micro-dataset").textContent = ds.filename;
    document.getElementById("micro-window").textContent = ds.date_range;
    document.getElementById("micro-anomaly").textContent = `${ds.anomaly_pct}% (${ds.anomaly_count.toLocaleString()})`;
    document.getElementById("micro-dq").textContent = `${ds.data_quality.quality_score}/100`;
  }

  function renderOverview(ds) {
    const score = ds.health.score;
    const circumference = 2 * Math.PI * 56;
    const offset = circumference * (1 - Math.max(0, Math.min(100, score)) / 100);
    const arc = document.getElementById("health-ring-arc");
    arc.style.strokeDasharray = circumference.toFixed(2);
    arc.style.strokeDashoffset = offset.toFixed(2);
    arc.style.stroke = statusColor(ds.health.status);

    document.getElementById("health-score-val").textContent = score;
    document.getElementById("health-tagline").textContent = ds.health.tagline || "Composite biological and ML health";
    const statusTag = document.getElementById("health-status-tag");
    statusTag.textContent = ds.health.status;
    statusTag.className = `badge-pill ${statusClass(ds.health.status)}`;

    const breakdownWrap = document.getElementById("health-breakdown");
    clear(breakdownWrap);
    const b = ds.health.breakdown || {};
    const items = [
      ["Water Quality Compliance (40%)", b.water_quality],
      ["ML Anomaly Health (25%)", b.anomaly_status],
      ["Sensor Stability CV (20%)", b.sensor_stability],
      ["Data Quality (15%)", b.data_quality]
    ];
    for (const [label, val] of items) {
      const pct = Math.round(Number(val || 0));
      const row = el("div");
      const head = el("div", "breakdown-item-head");
      head.append(el("span", "", label), el("strong", "mono", `${pct}%`));
      const track = el("div", "progress-track");
      const fill = el("div", "progress-fill");
      fill.style.inlineSize = `${Math.min(100, Math.max(0, pct))}%`;
      fill.style.background = pct >= 80 ? "#10b981" : pct >= 60 ? "#f59e0b" : "#ef4444";
      track.appendChild(fill);
      row.append(head, track);
      breakdownWrap.appendChild(row);
    }

    // Narrative
    const narrWrap = document.getElementById("narrative-content");
    clear(narrWrap);
    const narr = ds.summary_narrative || {};
    const blocks = [
      ["Operational Summary", narr.summary_text || "System telemetry evaluated."],
      ["Top Concern", narr.top_concern || "No critical excursion detected."],
      ["Recommended Attention", narr.recommended_attention || "Maintain routine sensor calibration and aeration."],
      ["Grounding Basis", narr.confidence || "Grounded in Verified Telemetry"]
    ];
    for (const [title, body] of blocks) {
      if (!body) continue;
      const box = el("div", "info-box");
      box.append(el("strong", "", title), el("span", "", body));
      narrWrap.appendChild(box);
    }

    // Alerts
    const alertsWrap = document.getElementById("alerts-content");
    clear(alertsWrap);
    for (const al of ds.alerts || []) {
      const cls = al.level === "CRITICAL" ? "info-box critical" : al.level === "WARNING" ? "info-box warning" : "info-box";
      const box = el("div", cls);
      box.append(
        el("strong", "", `${al.badge || ""} ${al.title}`),
        el("div", "", al.message),
        el("div", "muted-label", `Action: ${al.action}`)
      );
      alertsWrap.appendChild(box);
    }

    // NLG insights
    const nlgWrap = document.getElementById("nlg-content");
    clear(nlgWrap);
    const ins = ds.insights || {};
    const merged = [
      ...(ins.anomaly_insights || []),
      ...(ins.threshold_insights || []),
      ...(ins.statistical_insights || [])
    ];
    for (const item of merged) {
      const box = el("div", "info-box");
      box.append(
        el("strong", "", `${item.badge || ""} ${item.category}`),
        el("div", "", item.statement),
        el("div", "muted-label mono", item.metric_detail || "")
      );
      nlgWrap.appendChild(box);
    }

    // KPI Grid
    const kpiGrid = document.getElementById("kpi-grid");
    clear(kpiGrid);
    const thresholds = state.snapshot.thresholds || {};
    for (const st of ds.stats || []) {
      const cfg = thresholds[st.parameter];
      const inRange = cfg ? st.mean >= cfg.min && st.mean <= cfg.max : true;
      const card = el("article", "kpi-card");
      const head = el("div", "kpi-head");
      const badge = el("span", `badge-pill ${inRange ? "pill-healthy" : "pill-warning"}`, inRange ? "Nominal" : "Out of Band");
      head.append(el("span", "", st.display_name), badge);

      const val = el("div", "kpi-value mono", `${st.mean} ${st.unit === "—" ? "" : st.unit}`);
      const sub = el("div", "kpi-sub", `Range: ${st.min} – ${st.max} · CV: ${(st.cv * 100).toFixed(1)}%`);
      const series = ds.timeseries?.series?.[st.parameter] || [];
      const spark = buildSparklineSvg(series, inRange ? "#0d9488" : "#f59e0b");
      card.append(head, val, sub, spark);
      kpiGrid.appendChild(card);
    }
  }

  function renderWaterQuality(ds) {
    const nut = ds.nutrient_health || {};
    const nutBody = document.getElementById("nutrient-card-body");
    clear(nutBody);

    const grid = el("div", "mini-stat-grid");
    const items = [
      ["Nutrient Score", `${nut.score ?? "—"} / 100`],
      ["Availability", nut.availability_status || "—"],
      ["pH Uptake", nut.ph_uptake_status || "—"],
      ["Root Oxygen", nut.oxygen_status || "—"],
      ["Nitrate Mean", `${nut.nitrate_mean ?? "—"} mg/L`],
      ["NO₃ : NH₃ Ratio", nut.ratio_str || "—"]
    ];
    for (const [k, v] of items) {
      const cell = el("div", "mini-stat");
      cell.append(el("span", "", k), el("strong", "mono", v));
      grid.appendChild(cell);
    }
    nutBody.appendChild(grid);

    // Table
    const tbody = document.getElementById("compliance-tbody");
    clear(tbody);
    const statsByParam = Object.fromEntries((ds.stats || []).map((s) => [s.parameter, s]));
    for (const v of ds.violations || []) {
      const st = statsByParam[v.parameter] || {};
      const tr = el("tr");
      const th = el("th", "", v.display_name);
      const cells = [
        ["Safe Bounds", `${v.safe_range} ${v.unit === "—" ? "" : v.unit}`],
        ["Mean ± Std", st.mean !== undefined ? `${st.mean} ± ${st.std}` : "—"],
        ["CV", st.cv !== undefined ? `${(st.cv * 100).toFixed(1)}%` : "—"],
        ["Normal", v.normal_count.toLocaleString()],
        ["Warning", v.warning_count.toLocaleString()],
        ["Critical", v.critical_count.toLocaleString()],
        ["Violation %", `${v.violation_percentage}%`]
      ];
      tr.appendChild(th);
      for (const [label, text] of cells) {
        const td = el("td", "mono", text);
        td.setAttribute("data-label", label);
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
  }

  function renderTelemetryMeta(ds) {
    const anomWrap = document.getElementById("anomaly-kpi-row");
    clear(anomWrap);
    const aItems = [
      ["Evaluated Rows", ds.clean_rows.toLocaleString()],
      ["Flagged Anomalies", ds.anomaly_count.toLocaleString()],
      ["Anomaly Rate", `${ds.anomaly_pct}%`]
    ];
    for (const [k, v] of aItems) {
      const cell = el("div", "mini-stat");
      cell.append(el("span", "", k), el("strong", "mono", v));
      anomWrap.appendChild(cell);
    }

    const dqWrap = document.getElementById("dq-kpi-row");
    clear(dqWrap);
    const dItems = [
      ["Data Quality Score", `${ds.data_quality.quality_score}/100`],
      ["Completeness", `${ds.data_quality.completeness_pct}%`],
      ["Duplicates Removed", ds.data_quality.duplicate_rows.toLocaleString()],
      ["Invalid Values", ds.data_quality.invalid_values.toLocaleString()]
    ];
    for (const [k, v] of dItems) {
      const cell = el("div", "mini-stat");
      cell.append(el("span", "", k), el("strong", "mono", v));
      dqWrap.appendChild(cell);
    }
  }

  function renderMlScorecards() {
    const reg = state.snapshot.registry || {};
    const models = reg.models || {};
    const clf = models.classifier?.metrics || {};
    const dor = models.do_regressor?.metrics || {};
    const iso = models.isolation_forest || {};
    const km = models.kmeans || {};

    const wrap = document.getElementById("ml-scorecards");
    clear(wrap);
    const cards = [
      ["Random Forest Classifier", `${((clf.accuracy || 0) * 100).toFixed(2)}%`, `Macro F1: ${clf.f1_score || "—"} (${(clf.sample_count || 0).toLocaleString()} test)`],
      ["Isolation Forest", `${iso.anomaly_percentage ?? "—"}%`, `${(iso.anomaly_records || 0).toLocaleString()} outliers · ${iso.n_estimators || 200} trees`],
      ["DO Regressor (R²)", `${dor.r2_score ?? "—"}`, `MAE: ${dor.mae ?? "—"} mg/L · RMSE: ${dor.rmse ?? "—"}`],
      ["KMeans Cohorts", `${km.n_clusters ?? 3} Clusters`, `${km.n_ponds_trained ?? 12} ponds clustered via 2D PCA`]
    ];
    for (const [title, val, sub] of cards) {
      const c = el("article", "kpi-card");
      c.append(el("div", "kpi-head", title), el("div", "kpi-value mono", val), el("div", "kpi-sub", sub));
      wrap.appendChild(c);
    }
  }

  function renderClusterCards() {
    const pc = state.snapshot.pond_clusters || {};
    document.getElementById("cluster-subtitle").textContent =
      `Grouping ${pc.ponds?.length || 12} aquaponic ponds across 6 sensor means (${pc.explained_variance_pct || "—"}% PCA variance explained).`;

    const grid = document.getElementById("cluster-cards-grid");
    clear(grid);
    for (const [name, detail] of Object.entries(pc.details || {})) {
      const card = el("article", "ctrl-card");
      card.append(
        el("h3", "", `${name} (${detail.pond_count} ponds)`),
        el("p", "muted-text", detail.interpretation),
        el("div", "muted-label mono", (detail.ponds || []).join(" · "))
      );
      grid.appendChild(card);
    }
  }

  function renderActiveCharts() {
    if (typeof window.Plotly === "undefined") return;
    const ds = getActiveDataset();
    if (!ds) return;

    if (state.activeView === "telemetry") {
      const param = state.activeParam;
      const ts = ds.timeseries || {};
      const labels = ts.labels || [];
      const vals = ts.series?.[param] || [];
      const anomalies = ts.anomalies || [];
      const cfg = state.snapshot.thresholds?.[param];

      const normX = [], normY = [], anomX = [], anomY = [];
      for (let i = 0; i < labels.length; i++) {
        if (vals[i] === null || vals[i] === undefined) continue;
        if (anomalies[i] === 1) {
          anomX.push(labels[i]);
          anomY.push(vals[i]);
        } else {
          normX.push(labels[i]);
          normY.push(vals[i]);
        }
      }

      const traces = [
        {
          x: labels,
          y: vals,
          type: "scatter",
          mode: "lines",
          name: cfg ? cfg.display_name : param,
          line: { color: "#0284c7", width: 2 }
        },
        {
          x: anomX,
          y: anomY,
          type: "scatter",
          mode: "markers",
          name: "Isolation Forest Anomaly",
          marker: { color: "#ef4444", size: 8, symbol: "x" }
        }
      ];

      const shapes = cfg ? [{
        type: "rect",
        xref: "paper",
        x0: 0,
        x1: 1,
        yref: "y",
        y0: cfg.min,
        y1: cfg.max,
        fillcolor: "rgba(16, 185, 129, 0.12)",
        line: { width: 0 }
      }] : [];

      window.Plotly.newPlot("chart-timeseries", traces, {
        margin: { t: 28, r: 24, b: 48, l: 56 },
        yaxis: { title: cfg ? `${cfg.display_name} (${cfg.unit})` : param },
        xaxis: { title: "Chronological Sample Window" },
        shapes,
        legend: { orientation: "h", y: 1.12 },
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "#ffffff"
      }, { responsive: true, displayModeBar: false });
    }

    if (state.activeView === "water") {
      const viols = ds.violations || [];
      const names = viols.map((v) => v.display_name);
      const normPct = viols.map((v) => v.total_records ? (v.normal_count / v.total_records) * 100 : 0);
      const warnPct = viols.map((v) => v.total_records ? (v.warning_count / v.total_records) * 100 : 0);
      const critPct = viols.map((v) => v.total_records ? (v.critical_count / v.total_records) * 100 : 0);

      window.Plotly.newPlot("chart-compliance", [
        { x: names, y: normPct, name: "Normal %", type: "bar", marker: { color: "#10b981" } },
        { x: names, y: warnPct, name: "Warning %", type: "bar", marker: { color: "#f59e0b" } },
        { x: names, y: critPct, name: "Critical %", type: "bar", marker: { color: "#ef4444" } }
      ], {
        barmode: "stack",
        margin: { t: 24, r: 16, b: 48, l: 48 },
        yaxis: { title: "Share (%)", range: [0, 100] },
        legend: { orientation: "h", y: 1.15 },
        paper_bgcolor: "rgba(0,0,0,0)"
      }, { responsive: true, displayModeBar: false });
    }

    if (state.activeView === "ml") {
      const pts = state.snapshot.do_regression_points || [];
      const actuals = pts.map((p) => p.actual);
      const preds = pts.map((p) => p.predicted);
      const minV = actuals.length ? Math.min(...actuals, ...preds) : 0;
      const maxV = actuals.length ? Math.max(...actuals, ...preds) : 20;

      window.Plotly.newPlot("chart-do-scatter", [
        {
          x: actuals,
          y: preds,
          mode: "markers",
          type: "scatter",
          name: "Test Samples",
          marker: { color: "#0f766e", size: 7, opacity: 0.72 }
        },
        {
          x: [minV, maxV],
          y: [minV, maxV],
          mode: "lines",
          name: "Ideal 1:1 Line",
          line: { color: "#f97316", dash: "dash", width: 2 }
        }
      ], {
        margin: { t: 24, r: 20, b: 48, l: 52 },
        xaxis: { title: "Actual DO (mg/L)" },
        yaxis: { title: "Predicted DO (mg/L)" },
        legend: { orientation: "h", y: 1.12 },
        paper_bgcolor: "rgba(0,0,0,0)"
      }, { responsive: true, displayModeBar: false });

      const clfImp = state.snapshot.registry?.models?.classifier?.feature_importances || {};
      const regImp = state.snapshot.registry?.models?.do_regressor?.feature_importances || {};
      const feats = Object.keys(clfImp);
      window.Plotly.newPlot("chart-feature-importance", [
        {
          y: feats.map((f) => f.replace("_", " ")),
          x: feats.map((f) => clfImp[f] || 0),
          type: "bar",
          orientation: "h",
          name: "Classifier",
          marker: { color: "#0d9488" }
        },
        {
          y: feats.map((f) => f.replace("_", " ")),
          x: feats.map((f) => regImp[f] || 0),
          type: "bar",
          orientation: "h",
          name: "DO Regressor",
          marker: { color: "#0284c7" }
        }
      ], {
        barmode: "group",
        margin: { t: 24, r: 20, b: 44, l: 115 },
        xaxis: { title: "Importance Weight" },
        legend: { orientation: "h", y: 1.12 },
        paper_bgcolor: "rgba(0,0,0,0)"
      }, { responsive: true, displayModeBar: false });
    }

    if (state.activeView === "clusters") {
      const ponds = state.snapshot.pond_clusters?.ponds || [];
      const groups = {};
      for (const p of ponds) {
        if (!groups[p.cluster]) groups[p.cluster] = [];
        groups[p.cluster].push(p);
      }
      const palette = { "Cluster 1": "#0d9488", "Cluster 2": "#0284c7", "Cluster 3": "#f59e0b" };
      const traces = Object.entries(groups).map(([cname, arr]) => ({
        x: arr.map((p) => p.pca_1),
        y: arr.map((p) => p.pca_2),
        text: arr.map((p) => p.pond_id),
        customdata: arr.map((p) => `${p.display_name} (${p.records_count.toLocaleString()} rows)`),
        hovertemplate: "%{customdata}<br>PCA1: %{x:.3f}, PCA2: %{y:.3f}<extra></extra>",
        mode: "markers+text",
        textposition: "top center",
        name: cname,
        type: "scatter",
        marker: { size: 14, color: palette[cname] || "#6366f1", line: { width: 1.5, color: "#0f172a" } }
      }));

      window.Plotly.newPlot("chart-clusters", traces, {
        margin: { t: 28, r: 20, b: 48, l: 54 },
        xaxis: { title: "Principal Component 1" },
        yaxis: { title: "Principal Component 2" },
        legend: { orientation: "h", y: 1.12 },
        paper_bgcolor: "rgba(0,0,0,0)"
      }, { responsive: true, displayModeBar: false });
    }
  }

  function evaluateThresholdStatus(param, value) {
    const cfg = state.snapshot?.thresholds?.[param];
    if (!cfg) return "NORMAL";
    if (value >= cfg.min && value <= cfg.max) return "NORMAL";
    if ((value >= cfg.min - cfg.margin && value < cfg.min) || (value > cfg.max && value <= cfg.max + cfg.margin)) {
      return "WARNING";
    }
    return "CRITICAL";
  }

  function updateSimulatorOutput() {
    const v = state.simValues;
    const statuses = {};
    for (const p of CORE_PARAMS) {
      statuses[p] = evaluateThresholdStatus(p, v[p]);
    }

    const factors = [];
    if (v.ammonia > 1.0) factors.push("Ammonia toxicity (> 1.0 mg/L) impairs fish gill respiration and biofilter health.");
    if (v.ph < 6.5) factors.push("Acidic pH (< 6.5) suppresses Nitrosomonas and Nitrobacter nitrification.");
    else if (v.ph > 8.0) factors.push("Alkaline pH (> 8.0) shifts NH4+ toward toxic un-ionized ammonia (NH3).");
    if (v.dissolved_oxygen < 5.0) factors.push("Hypoxic Dissolved Oxygen (< 5.0 mg/L) risks acute fish respiratory stress.");
    if (v.temperature > 30.0) factors.push("High temperature (> 30°C) lowers oxygen solubility and increases metabolic demand.");
    else if (v.temperature < 22.0) factors.push("Low temperature (< 22°C) slows biological ammonia oxidation.");
    if (v.nitrate > 150.0) factors.push("Elevated nitrate (> 150 mg/L) signals nutrient buildup; perform partial top-off.");
    if (v.turbidity > 100.0) factors.push("High turbidity (> 100 NTU) indicates suspended solids overload on mechanical filters.");
    if (!factors.length) factors.push("All simulated parameters remain within harmonious aquaponic equilibrium.");

    const vals = Object.values(statuses);
    let score = 15;
    let label = "Low Risk (Safe)";
    let cls = "pill-healthy";
    if (vals.includes("CRITICAL")) {
      score = 85;
      label = "High Risk (Critical)";
      cls = "pill-critical";
    } else if (vals.includes("WARNING")) {
      score = 50;
      label = "Moderate Caution";
      cls = "pill-warning";
    }

    const pill = document.getElementById("sim-risk-pill");
    pill.textContent = label;
    pill.className = `badge-pill ${cls}`;
    document.getElementById("sim-risk-score").textContent = `${score} / 100`;
    const fill = document.getElementById("sim-risk-fill");
    fill.style.inlineSize = `${score}%`;
    fill.style.background = score >= 80 ? "#ef4444" : score >= 45 ? "#f59e0b" : "#10b981";

    const paramGrid = document.getElementById("sim-param-grid");
    clear(paramGrid);
    for (const s of PARAM_SLIDERS) {
      const st = statuses[s.key];
      const chip = el("div", "sim-param-chip");
      const badge = el("span", `badge-pill ${statusClass(st)}`, st);
      chip.append(el("div", "", s.label), el("strong", "mono", `${v[s.key]} ${s.unit === "—" ? "" : s.unit} `), badge);
      paramGrid.appendChild(chip);
    }

    const fList = document.getElementById("sim-factors-list");
    clear(fList);
    for (const f of factors) {
      fList.appendChild(el("li", "", f));
    }
  }

  function initSimulator() {
    const wrap = document.getElementById("sim-controls");
    clear(wrap);
    const inputMap = {};

    for (const s of PARAM_SLIDERS) {
      const row = el("div", "slider-row");
      const head = el("div", "slider-head");
      const lbl = el("label", "", s.label);
      lbl.setAttribute("for", `sim-${s.key}`);
      const valOut = el("span", "mono", String(state.simValues[s.key]));
      head.append(lbl, valOut);

      const input = document.createElement("input");
      input.type = "range";
      input.id = `sim-${s.key}`;
      input.min = String(s.min);
      input.max = String(s.max);
      input.step = String(s.step);
      input.value = String(state.simValues[s.key]);
      input.addEventListener("input", () => {
        state.simValues[s.key] = parseFloat(input.value);
        valOut.textContent = input.value;
        updateSimulatorOutput();
      });

      inputMap[s.key] = { input, valOut };
      row.append(head, input);
      wrap.appendChild(row);
    }

    const presets = {
      optimal: { temperature: 26.0, ph: 7.1, dissolved_oxygen: 7.5, ammonia: 0.25, nitrate: 60, turbidity: 25 },
      ammonia: { temperature: 28.5, ph: 8.4, dissolved_oxygen: 6.2, ammonia: 2.4, nitrate: 95, turbidity: 58 },
      hypoxia: { temperature: 32.5, ph: 6.2, dissolved_oxygen: 2.8, ammonia: 1.4, nitrate: 165, turbidity: 112 }
    };

    for (const btn of document.querySelectorAll("[data-preset]")) {
      btn.addEventListener("click", () => {
        const p = presets[btn.dataset.preset];
        if (!p) return;
        for (const [k, val] of Object.entries(p)) {
          state.simValues[k] = val;
          if (inputMap[k]) {
            inputMap[k].input.value = String(val);
            inputMap[k].valOut.textContent = String(val);
          }
        }
        updateSimulatorOutput();
      });
    }

    updateSimulatorOutput();
  }

  function renderAllForActiveDataset() {
    const ds = getActiveDataset();
    if (!ds) return;
    renderHeaderAndSidebar(ds);
    renderOverview(ds);
    renderTelemetryMeta(ds);
    renderWaterQuality(ds);
    renderActiveCharts();
  }

  async function bootstrap() {
    initNavigation();
    initTabs();

    try {
      const resp = await fetch("/data/telemetry_snapshot.json");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      state.snapshot = await resp.json();

      const dsSelect = document.getElementById("dataset-select");
      clear(dsSelect);
      state.snapshot.datasets.forEach((ds, idx) => {
        const opt = el("option", "", `${ds.name} (${ds.clean_rows.toLocaleString()} rows)`);
        opt.value = String(idx);
        dsSelect.appendChild(opt);
      });
      dsSelect.addEventListener("change", () => {
        state.activeDatasetIdx = Number(dsSelect.value);
        renderAllForActiveDataset();
      });

      const paramSelect = document.getElementById("param-select");
      clear(paramSelect);
      for (const p of CORE_PARAMS) {
        const cfg = state.snapshot.thresholds?.[p];
        const opt = el("option", "", cfg ? `${cfg.display_name} (${cfg.unit})` : p);
        opt.value = p;
        paramSelect.appendChild(opt);
      }
      paramSelect.value = state.activeParam;
      paramSelect.addEventListener("change", () => {
        state.activeParam = paramSelect.value;
        renderActiveCharts();
      });

      document.getElementById("loading-banner").hidden = true;
      renderMlScorecards();
      renderClusterCards();
      initSimulator();
      renderAllForActiveDataset();
    } catch (err) {
      const banner = document.getElementById("loading-banner");
      banner.textContent = `Failed to load telemetry snapshot: ${err.message}`;
    }
  }

  document.addEventListener("DOMContentLoaded", bootstrap);
})();
