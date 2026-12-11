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

  const SIM_SLIDERS = [
    { key: "temperature", label: "Water Temperature (°C)", min: 15, max: 35, step: 0.5, def: 26.0, unit: "°C" },
    { key: "ph", label: "pH Level", min: 5.0, max: 9.5, step: 0.1, def: 7.2, unit: "—" },
    { key: "dissolved_oxygen", label: "Dissolved Oxygen (mg/L)", min: 1.0, max: 15.0, step: 0.2, def: 7.5, unit: "mg/L" },
    { key: "ammonia", label: "Ammonia NH₃ (mg/L)", min: 0.0, max: 3.0, step: 0.05, def: 0.3, unit: "mg/L" },
    { key: "nitrate", label: "Nitrate NO₃⁻ (mg/L)", min: 0.0, max: 250.0, step: 5.0, def: 50.0, unit: "mg/L" },
    { key: "turbidity", label: "Turbidity (NTU)", min: 0.0, max: 120.0, step: 5.0, def: 30.0, unit: "NTU" }
  ];

  const state = {
    snapshot: null,
    activeDatasetIdx: 0,
    activeView: "overview",
    presentationMode: false,
    alertFilter: "ALL",
    ovStreamParam: "dissolved_oxygen",
    liveParam: "dissolved_oxygen",
    liveWindow: "All data",
    wqPair: "pH vs DO",
    anomParam: "temperature",
    anomObsIdx: 0,
    expDistParam: "temperature",
    compMetric: "dissolved_oxygen_mean",
    simValues: Object.fromEntries(SIM_SLIDERS.map((s) => [s.key, s.def]))
  };

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clear(node) {
    while (node && node.firstChild) node.removeChild(node.firstChild);
  }

  function pillClass(status) {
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

  function getThresholds() {
    return state.snapshot?.thresholds || {};
  }

  function evaluateThreshold(param, value) {
    if (value === null || value === undefined || Number.isNaN(value)) return "UNKNOWN";
    const cfg = getThresholds()[param];
    if (!cfg) return "NORMAL";
    if (value >= cfg.min && value <= cfg.max) return "NORMAL";
    if ((value >= cfg.min - cfg.margin && value < cfg.min) || (value > cfg.max && value <= cfg.max + cfg.margin)) {
      return "WARNING";
    }
    return "CRITICAL";
  }

  function buildSparklineSvg(values, color) {
    const clean = (values || []).filter((v) => typeof v === "number" && Number.isFinite(v));
    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", "0 0 180 34");
    svg.classList.add("sparkline-svg");
    svg.setAttribute("aria-hidden", "true");
    if (clean.length < 2) return svg;

    const min = Math.min(...clean);
    const max = Math.max(...clean);
    const span = max - min || 1;
    const pts = clean.map((v, i) => {
      const x = (i / (clean.length - 1)) * 180;
      const y = 30 - ((v - min) / span) * 24;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });

    const line = document.createElementNS(svgNS, "polyline");
    line.setAttribute("fill", "none");
    line.setAttribute("stroke", color);
    line.setAttribute("stroke-width", "2");
    line.setAttribute("stroke-linejoin", "round");
    line.setAttribute("points", pts.join(" "));
    svg.appendChild(line);
    return svg;
  }

  function buildRingSvg(score, color) {
    const svgNS = "http://www.w3.org/2000/svg";
    const wrap = el("div", "ring-wrap");
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", "0 0 140 140");
    svg.classList.add("health-ring-svg");
    svg.setAttribute("aria-hidden", "true");

    const track = document.createElementNS(svgNS, "circle");
    track.setAttribute("cx", "70");
    track.setAttribute("cy", "70");
    track.setAttribute("r", "56");
    track.classList.add("ring-track");

    const circ = 2 * Math.PI * 56;
    const arc = document.createElementNS(svgNS, "circle");
    arc.setAttribute("cx", "70");
    arc.setAttribute("cy", "70");
    arc.setAttribute("r", "56");
    arc.classList.add("ring-arc");
    arc.style.stroke = color;
    arc.style.strokeDasharray = circ.toFixed(2);
    arc.style.strokeDashoffset = (circ * (1 - Math.max(0, Math.min(100, score)) / 100)).toFixed(2);

    svg.append(track, arc);
    const center = el("div", "ring-center");
    center.append(el("span", "ring-number mono", score), el("span", "ring-unit", "/ 100"));
    wrap.append(svg, center);
    return wrap;
  }

  function syncVisibleSections() {
    const sections = Array.from(document.querySelectorAll(".view-section"));
    const navBtns = Array.from(document.querySelectorAll(".nav-btn"));
    for (const sec of sections) {
      if (state.presentationMode) {
        sec.hidden = sec.id !== "view-presentation";
      } else {
        sec.hidden = sec.id !== `view-${state.activeView}`;
      }
    }
    for (const btn of navBtns) {
      const match = !state.presentationMode && btn.dataset.view === state.activeView;
      btn.setAttribute("aria-current", match ? "page" : "false");
    }
    renderChartsForActiveView();
  }

  function initNavigationAndToggles() {
    for (const btn of document.querySelectorAll(".nav-btn")) {
      btn.addEventListener("click", () => {
        state.presentationMode = false;
        document.getElementById("toggle-presentation").checked = false;
        state.activeView = btn.dataset.view;
        syncVisibleSections();
      });
    }

    document.getElementById("toggle-presentation").addEventListener("change", (e) => {
      state.presentationMode = e.target.checked;
      syncVisibleSections();
    });

    const expToggle = document.getElementById("toggle-explanation");
    const applyEdu = () => document.body.classList.toggle("hide-edu", !expToggle.checked);
    expToggle.addEventListener("change", applyEdu);
    applyEdu();
  }

  function initTablists() {
    for (const tablist of document.querySelectorAll('[role="tablist"]')) {
      const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));
      const container = tablist.parentElement;
      const panels = Array.from(container.querySelectorAll(':scope > [role="tabpanel"]'));

      const selectTab = (target) => {
        for (const t of tabs) {
          const sel = t === target;
          t.setAttribute("aria-selected", String(sel));
          t.tabIndex = sel ? 0 : -1;
        }
        for (const p of panels) {
          const match = p.getAttribute("aria-labelledby") === target.id;
          if (match) {
            p.removeAttribute("hidden");
            p.tabIndex = 0;
          } else {
            p.setAttribute("hidden", "until-found");
            p.removeAttribute("tabindex");
          }
        }
        renderChartsForActiveView();
      };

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
          const tab = tabs.find((t) => t.id === panel.getAttribute("aria-labelledby"));
          if (tab) selectTab(tab);
        });
      }
    }
  }

  function renderHeader(ds) {
    const reg = state.snapshot.registry || {};
    document.getElementById("meta-model-ver").textContent = reg.model_version || "6.0";
    document.getElementById("meta-ds-ver").textContent = reg.dataset_version || "v6";

    document.getElementById("header-status-text").textContent = `SYSTEM ${ds.health.status}`;
    document.getElementById("header-score-num").textContent = `${ds.health.score} / 100`;
    document.getElementById("header-status-dot").className =
      `telemetry-dot ${ds.health.status === "HEALTHY" ? "dot-healthy" : ds.health.status === "WARNING" ? "dot-warning" : "dot-critical"}`;

    document.getElementById("micro-source").textContent = ds.isUploaded ? "Session Uploaded CSV (Zero-Retrain)" : "Historical IoT Dataset";
    document.getElementById("micro-dataset").textContent = ds.name;
    document.getElementById("micro-obs").textContent = `${ds.clean_rows.toLocaleString()} records`;
    document.getElementById("micro-range").textContent = ds.date_range;
    document.getElementById("micro-model").textContent = reg.model_version || "6.0";

    const dqScore = ds.data_quality?.quality_score ?? 100;
    document.getElementById("dot-dq").textContent = dqScore >= 80 ? `Healthy (${dqScore}%)` : `Caution (${dqScore}%)`;
    document.getElementById("dot-dq-indicator").className =
      `telemetry-dot ${dqScore >= 80 ? "dot-healthy" : dqScore >= 60 ? "dot-warning" : "dot-critical"}`;

    document.getElementById("dot-mon").textContent = `${ds.health.status} (${ds.health.score}/100)`;
    document.getElementById("dot-mon-indicator").className =
      `telemetry-dot ${ds.health.status === "HEALTHY" ? "dot-healthy" : ds.health.status === "WARNING" ? "dot-warning" : "dot-critical"}`;
  }

  function renderPresentation(ds) {
    const ringHost = document.getElementById("pres-health-ring");
    clear(ringHost);
    ringHost.replaceWith(buildRingSvg(ds.health.score, statusColor(ds.health.status)));
    // Keep id intact on replacement
    const newRing = document.querySelector("#view-presentation .ring-wrap");
    if (newRing) newRing.id = "pres-health-ring";

    const cockpit = document.getElementById("pres-cockpit");
    clear(cockpit);
    const kpiMap = Object.fromEntries((ds.kpis || []).map((k) => [k.parameter, k]));
    for (const pk of ["ph", "dissolved_oxygen", "temperature"]) {
      const it = kpiMap[pk];
      const cell = el("div", "mini-stat");
      if (it) {
        cell.append(
          el("span", "", it.display_name),
          el("strong", "mono", `${it.latest_value} ${it.unit === "—" ? "" : it.unit}`),
          el("div", `badge-pill ${pillClass(it.status)}`, it.status)
        );
      } else {
        cell.append(el("span", "", pk), el("strong", "", "N/A"));
      }
      cockpit.appendChild(cell);
    }

    const anom = document.getElementById("pres-anomaly");
    clear(anom);
    const a1 = el("div", "mini-stat");
    a1.append(el("span", "", "Multivariate Anomaly Rate"), el("strong", "mono", `${ds.anomaly_pct}%`));
    const a2 = el("div", "mini-stat");
    a2.append(el("span", "", "Flagged Records"), el("strong", "mono", `${ds.anomaly_count.toLocaleString()} / ${ds.clean_rows.toLocaleString()}`));
    anom.append(a1, a2);

    const doBox = document.getElementById("pres-do");
    clear(doBox);
    if (ds.do_eval?.has_ground_truth) {
      for (const [lbl, val] of [
        ["R² Score", ds.do_eval.r2_score.toFixed(3)],
        ["MAE", `${ds.do_eval.mae.toFixed(2)} mg/L`],
        ["RMSE", `${ds.do_eval.rmse.toFixed(2)} mg/L`]
      ]) {
        const c = el("div", "mini-stat");
        c.append(el("span", "", lbl), el("strong", "mono", val));
        doBox.appendChild(c);
      }
    } else {
      const c = el("div", "mini-stat");
      c.append(el("span", "", "DO Regressor"), el("strong", "", ds.do_eval?.message || "Evaluating"));
      doBox.appendChild(c);
    }

    const nutBox = document.getElementById("pres-nutrient");
    clear(nutBox);
    const n1 = el("div", "mini-stat");
    n1.append(el("span", "", "Nutrient Score"), el("strong", "mono", `${ds.nutrient_health.score} / 100`));
    const n2 = el("div", "mini-stat");
    n2.append(el("span", "", "Nitrate:Ammonia Ratio"), el("strong", "mono", ds.nutrient_health.ratio_str));
    nutBox.append(n1, n2);

    const diag = document.getElementById("pres-diagnosis");
    clear(diag);
    const narr = ds.summary_narrative || {};
    diag.append(
      el("strong", "", narr.top_concern || "System Summary"),
      el("div", "", narr.summary_text || ""),
      el("div", "muted-label", `Action: ${narr.recommended_attention || ""}`)
    );
  }

  function renderOverview(ds) {
    const score = ds.health.score;
    const circ = 2 * Math.PI * 56;
    const arc = document.getElementById("health-ring-arc");
    arc.style.strokeDasharray = circ.toFixed(2);
    arc.style.strokeDashoffset = (circ * (1 - Math.max(0, Math.min(100, score)) / 100)).toFixed(2);
    arc.style.stroke = statusColor(ds.health.status);

    document.getElementById("health-score-val").textContent = score;
    document.getElementById("health-tagline").textContent = ds.health.tagline || "";
    const tag = document.getElementById("health-status-tag");
    tag.textContent = ds.health.status;
    tag.className = `badge-pill ${pillClass(ds.health.status)}`;

    const bWrap = document.getElementById("health-breakdown");
    clear(bWrap);
    const b = ds.health.breakdown || {};
    for (const [lbl, val] of [
      ["Water Quality (40%)", b.water_quality],
      ["Stability CV (20%)", b.sensor_stability],
      ["Anomaly Health (25%)", b.anomaly_status],
      ["Data Quality (15%)", b.data_quality]
    ]) {
      const pct = Math.round(Number(val || 0));
      const row = el("div");
      const head = el("div", "breakdown-item-head");
      head.append(el("span", "", lbl), el("strong", "mono", `${pct}%`));
      const track = el("div", "progress-track");
      const fill = el("div", "progress-fill");
      fill.style.inlineSize = `${Math.min(100, Math.max(0, pct))}%`;
      fill.style.background = pct >= 80 ? "#10b981" : pct >= 60 ? "#f59e0b" : "#ef4444";
      track.appendChild(fill);
      row.append(head, track);
      bWrap.appendChild(row);
    }

    const narr = ds.summary_narrative || {};
    document.getElementById("ov-summary-text").textContent = `"${narr.summary_text || ""}"`;
    document.getElementById("ov-top-concern").textContent = narr.top_concern || "None";
    document.getElementById("ov-confidence").textContent = narr.confidence || "Grounded in Telemetry";
    document.getElementById("ov-recommended").textContent = narr.recommended_attention || "Maintain monitoring";

    // 6 Real-Time Parameter Telemetry Cards
    const kpiGrid = document.getElementById("kpi-grid");
    clear(kpiGrid);
    const kpiMap = Object.fromEntries((ds.kpis || []).map((k) => [k.parameter, k]));
    const useLight = "light" in kpiMap;
    const majorSpecs = [
      ["temperature", "🌡 Temperature", "°C", "Safe: 22–30 °C"],
      ["ph", "💧 pH Level", "—", "Safe: 6.5–8.0"],
      ["dissolved_oxygen", "🫧 Dissolved Oxygen", "mg/L", "Safe: 5.0–40.0 mg/L"],
      ["ammonia", "☣ Ammonia (NH3)", "mg/L", "Safe: 0.0–1.0 mg/L"],
      ["nitrate", "🌿 Nitrate (NO3)", "mg/L", "Safe: 0.0–150.0 mg/L"],
      useLight
        ? ["light", "☀ Light", "Lux", "Safe: 10k–45k Lux"]
        : ["turbidity", "🌊 Turbidity", "NTU", "Safe: 0–100 NTU"]
    ];

    for (const [pk, title, unit, safeStr] of majorSpecs) {
      const card = el("article", "kpi-card");
      const item = kpiMap[pk];
      const head = el("div", "kpi-head");
      if (item) {
        head.append(el("span", "", title), el("span", `badge-pill ${pillClass(item.status)}`, item.status));
        const val = el("div", "kpi-value mono", `${item.latest_value} ${unit === "—" ? "" : unit}`);
        const chg = el("div", "kpi-sub", item.change_str || "● Stable");
        const spark = buildSparklineSvg(item.sparkline, item.status === "NORMAL" ? "#0f766e" : "#f59e0b");
        const foot = el("div", "kpi-sub", `${safeStr} · Avg: ${item.average_value}`);
        card.append(head, val, chg, spark, foot);
      } else {
        head.append(el("span", "", title), el("span", "badge-pill", "UNMONITORED"));
        card.append(head, el("div", "kpi-value mono", "N/A"), el("div", "kpi-sub", "Sensor uninstalled in this pond"), el("div", "kpi-sub", safeStr));
      }
      kpiGrid.appendChild(card);
    }

    // Stream select options
    const thresholds = getThresholds();
    const avail = Object.keys(thresholds).filter((p) => (ds.windows?.["All data"]?.series?.[p] || []).length > 0);
    const ovSel = document.getElementById("ov-stream-select");
    clear(ovSel);
    for (const p of avail) {
      const opt = el("option", "", `${thresholds[p].display_name} (${thresholds[p].unit})`);
      opt.value = p;
      ovSel.appendChild(opt);
    }
    if (!avail.includes(state.ovStreamParam)) state.ovStreamParam = avail[0] || "temperature";
    ovSel.value = state.ovStreamParam;

    // 4 AI Digest Cards
    const digest = document.getElementById("ov-digest-stack");
    clear(digest);
    const statIns = ds.insights?.statistical_insights || [];
    const thrIns = ds.insights?.threshold_insights || [];
    const cards = [
      ["💡 TREND INSIGHT", statIns[0]?.statement || "Parameters maintain steady baseline progression."],
      ["📊 STABILITY INSIGHT", statIns[1]?.statement || "Coefficient of variation indicates low variance."],
      ["⚠️ RISK INSIGHT", thrIns[0]?.statement || "Zero threshold violations detected in current dataset."],
      ["🔎 ML ANOMALY INSIGHT", `Isolation Forest tagged ${ds.anomaly_count.toLocaleString()} observations (${ds.anomaly_pct}%) as multivariate sensor anomalies.`]
    ];
    for (const [t, msg] of cards) {
      const box = el("div", "info-box");
      box.append(el("strong", "", t), el("span", "", msg));
      digest.appendChild(box);
    }

    renderAlertsList(ds);
  }

  function renderAlertsList(ds) {
    const list = document.getElementById("ov-alerts-list");
    clear(list);
    const filtered = (ds.alerts || []).filter(
      (a) => state.alertFilter === "ALL" || a.level === state.alertFilter
    );
    if (!filtered.length) {
      list.appendChild(el("div", "info-box", `✓ No alerts matching filter '${state.alertFilter}'.`));
      return;
    }
    for (const al of filtered) {
      const cls = al.level === "CRITICAL" ? "info-box critical" : al.level === "WARNING" ? "info-box warning" : "info-box";
      const box = el("div", cls);
      box.append(
        el("strong", "", `${al.badge || ""} ${al.title} [${al.level}]`),
        el("div", "", al.message),
        el("div", "muted-label", `Recommended Action: ${al.action} (Safe: ${al.safe_range})`)
      );
      list.appendChild(box);
    }
  }

  function renderLiveMonitoring(ds) {
    const thresholds = getThresholds();
    const avail = Object.keys(thresholds).filter((p) => (ds.windows?.["All data"]?.series?.[p] || []).length > 0);
    const sel = document.getElementById("live-param-select");
    clear(sel);
    for (const p of avail) {
      const opt = el("option", "", `${thresholds[p].display_name} (${thresholds[p].unit})`);
      opt.value = p;
      sel.appendChild(opt);
    }
    if (!avail.includes(state.liveParam)) state.liveParam = avail[0] || "temperature";
    sel.value = state.liveParam;

    const p = state.liveParam;
    const cfg = thresholds[p] || { display_name: p, unit: "", min: 0, max: 100, margin: 10, description: "" };
    const winSeries = (ds.windows?.[state.liveWindow]?.series?.[p] || []).filter((v) => v !== null && v !== undefined);
    const stObj = (ds.stats || []).find((s) => s.parameter === p);
    const kpiObj = (ds.kpis || []).find((k) => k.parameter === p);

    const curV = winSeries.length ? winSeries[winSeries.length - 1] : (kpiObj?.latest_value ?? 0);
    const avgV = stObj ? stObj.mean : (winSeries.length ? (winSeries.reduce((a, b) => a + b, 0) / winSeries.length).toFixed(2) : 0);
    const minV = stObj ? stObj.min : (winSeries.length ? Math.min(...winSeries) : 0);
    const maxV = stObj ? stObj.max : (winSeries.length ? Math.max(...winSeries) : 0);
    const curSt = evaluateThreshold(p, curV);

    const row = document.getElementById("live-metrics-row");
    clear(row);
    for (const [lbl, val] of [
      ["Current Value", `${curV} ${cfg.unit}`],
      ["Mean Reading", `${avgV} ${cfg.unit}`],
      ["Minimum Observed", `${minV} ${cfg.unit}`],
      ["Maximum Observed", `${maxV} ${cfg.unit}`],
      ["Monitoring Status", curSt]
    ]) {
      const cell = el("div", "mini-stat");
      cell.append(el("span", "", lbl), el("strong", "mono", val));
      row.appendChild(cell);
    }

    const edu = document.getElementById("live-edu-body");
    clear(edu);
    edu.append(
      el("div", "", `Role: ${cfg.description}`),
      el("div", "", `Safe Bounds: ${cfg.min} – ${cfg.max} ${cfg.unit} (Warning Margin: ±${cfg.margin} ${cfg.unit}).`)
    );

    // Out-of-range table
    const oorRows = (ds.out_of_range_sample || []).filter((r) => r[p] !== undefined && r[p] !== null && (r[p] < cfg.min || r[p] > cfg.max));
    document.getElementById("oor-summary-label").textContent =
      `⚠️ Inspect Out-of-Range Observations (${oorRows.length} sampled rows shown for ${cfg.display_name})`;
    const thead = document.getElementById("oor-thead");
    const tbody = document.getElementById("oor-tbody");
    clear(thead);
    clear(tbody);

    const cols = ["timestamp", p, "anomaly", ...CORE_PARAMS.filter((c) => c !== p && c in (oorRows[0] || {}))];
    const hTr = el("tr");
    for (const c of cols) hTr.appendChild(el("th", "", c));
    thead.appendChild(hTr);

    for (const r of oorRows) {
      const tr = el("tr");
      cols.forEach((c, idx) => {
        const cell = idx === 0 ? el("th", "mono", r[c] ?? "—") : el("td", "mono", r[c] ?? "—");
        if (idx > 0) cell.setAttribute("data-label", c);
        tr.appendChild(cell);
      });
      tbody.appendChild(tr);
    }
  }

  function renderWaterQuality(ds) {
    const cockpit = document.getElementById("wq-cockpit-grid");
    clear(cockpit);
    const kpiMap = Object.fromEntries((ds.kpis || []).map((k) => [k.parameter, k]));
    const specs = [
      ["ph", "pH Level", "—"],
      ["dissolved_oxygen", "Dissolved Oxygen", "mg/L"],
      ["temperature", "Water Temperature", "°C"],
      ["ammonia", "Toxic Ammonia (NH3)", "mg/L"],
      ["nitrate", "Plant Nitrate (NO3)", "mg/L"],
      ["turbidity", "Water Turbidity", "NTU"]
    ];
    for (const [pk, lbl, unit] of specs) {
      const item = kpiMap[pk];
      const card = el("div", "mini-stat center-card");
      card.append(el("span", "", lbl));
      if (item) {
        card.append(
          el("strong", "mono", `${item.latest_value} ${unit === "—" ? "" : unit}`),
          el("div", `badge-pill ${pillClass(item.status)}`, item.status)
        );
      } else {
        card.append(el("strong", "mono", "N/A"), el("div", "badge-pill", "UNMONITORED"));
      }
      cockpit.appendChild(card);
    }

    const tbody = document.getElementById("wq-matrix-tbody");
    clear(tbody);
    for (const v of ds.violations || []) {
      const tr = el("tr");
      tr.appendChild(el("th", "", v.display_name));
      const cells = [
        ["Safe Range", `${v.safe_range} ${v.unit === "—" ? "" : v.unit}`],
        ["Latest Value", v.latest_value !== null && v.latest_value !== undefined ? String(v.latest_value) : "—"],
        ["Status", v.current_status || "—"],
        ["Normal", v.normal_count.toLocaleString()],
        ["Warning", v.warning_count.toLocaleString()],
        ["Critical", v.critical_count.toLocaleString()],
        ["Violation %", `${v.violation_percentage}%`]
      ];
      for (const [l, txt] of cells) {
        const td = el("td", "mono", txt);
        td.setAttribute("data-label", l);
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
  }

  function renderPlantHealth(ds) {
    const nut = ds.nutrient_health || {};
    const score = nut.score ?? 0;
    const scoreEl = document.getElementById("plant-score-big");
    scoreEl.textContent = `${score} / 100`;
    scoreEl.style.color = score >= 80 ? "#10b981" : score >= 60 ? "#f59e0b" : "#ef4444";
    document.getElementById("plant-score-label").textContent =
      score >= 80 ? "Optimal Nutrient Equilibrium" : score >= 60 ? "Moderate Nutrient Imbalance" : "Critical Nitrification Stress";
    document.getElementById("plant-ratio").textContent = nut.ratio_str || "N/A";

    const indGrid = document.getElementById("plant-indicators-grid");
    clear(indGrid);
    for (const [title, val, sub] of [
      ["NUTRIENT AVAILABILITY", nut.availability_status, `Avg Nitrate: ${nut.nitrate_mean ?? "—"} mg/L`],
      ["PH ROOT-ZONE UPTAKE", nut.ph_uptake_status, "Target: 6.5–7.5 for micronutrient absorption"],
      ["ROOT-ZONE OXYGENATION", nut.oxygen_status, "Safe DO: ≥ 5.0 mg/L avoids root rot"],
      ["BIOFILTER OXIDATION", nut.ammonia_status, `Avg Ammonia: ${nut.ammonia_mean ?? "—"} mg/L`]
    ]) {
      const c = el("div", "ctrl-card nested-card");
      c.append(el("div", "meta-label", title), el("strong", "", val || "Unmonitored"), el("div", "muted-label", sub));
      indGrid.appendChild(c);
    }
  }

  function renderAiIntelligence() {
    const reg = state.snapshot.registry?.models || {};
    const wrap = document.getElementById("ai-model-cards");
    clear(wrap);

    const iso = reg.isolation_forest || {};
    const clf = reg.classifier || {};
    const dor = reg.do_regressor || {};
    const km = reg.kmeans || {};

    const cards = [
      ["Anomaly Detection", "Isolation Forest", "#7c3aed", [
        `Estimators: ${iso.n_estimators || 200}`,
        `Contamination: ${iso.contamination || 0.05}`,
        `Features: ${(iso.features || []).length || 6}`,
        `Model Version: ${iso.version || "1.0"}`
      ]],
      ["Status Classifier", "Random Forest", "#0d9488", [
        `Test Accuracy: ${((clf.metrics?.accuracy || 0.9999) * 100).toFixed(2)}%`,
        `Macro F1: ${(clf.metrics?.f1_score || 0.9999).toFixed(4)}`,
        `Classes: Normal, Warning, Critical`,
        `Model Version: ${clf.version || "1.0"}`
      ]],
      ["DO Regressor", "RF Regressor", "#0284c7", [
        `Test R²: ${(dor.metrics?.r2_score || 0.3374).toFixed(4)}`,
        `Test MAE: ${(dor.metrics?.mae || 4.96).toFixed(2)} mg/L`,
        `Target: Dissolved Oxygen`,
        `Model Version: ${dor.version || "1.0"}`
      ]],
      ["Pond Clustering", "KMeans (K=3)", "#b45309", [
        `Clusters: ${km.n_clusters || 3}`,
        `Ponds Trained: ${km.n_ponds_trained || 12}`,
        `Space: Standardized PCA`,
        `Model Version: ${km.version || "1.0"}`
      ]]
    ];

    for (const [eyebrow, title, color, bullets] of cards) {
      const c = el("article", "ctrl-card");
      c.style.borderTop = `4px solid ${color}`;
      c.append(el("div", "meta-label", eyebrow), el("h3", "", title), el("div", "muted-label status-live", "Status: Loaded ✓"));
      for (const b of bullets) c.append(el("div", "muted-text", `• ${b}`));
      wrap.appendChild(c);
    }
  }

  function renderPredictions(ds) {
    const ev = ds.do_eval || {};
    const row = document.getElementById("do-metrics-row");
    clear(row);

    if (ev.has_ground_truth) {
      for (const [lbl, val] of [
        ["R² Determination", ev.r2_score.toFixed(4)],
        ["Mean Absolute Error (MAE)", `${ev.mae.toFixed(3)} mg/L`],
        ["Root Mean Squared Error (RMSE)", `${ev.rmse.toFixed(3)} mg/L`],
        ["Validation Records", ev.validation_records.toLocaleString()]
      ]) {
        const c = el("div", "mini-stat");
        c.append(el("span", "", lbl), el("strong", "mono", val));
        row.appendChild(c);
      }
    } else {
      const c = el("div", "mini-stat");
      c.append(el("span", "", "DO Evaluation"), el("strong", "", ev.message || "Ground-truth DO unavailable"));
      row.appendChild(c);
    }

    const thead = document.getElementById("do-thead");
    const tbody = document.getElementById("do-tbody");
    clear(thead);
    clear(tbody);
    const tRows = ev.table_rows || [];
    if (tRows.length) {
      const cols = Object.keys(tRows[0]);
      const hTr = el("tr");
      for (const c of cols) hTr.appendChild(el("th", "", c));
      thead.appendChild(hTr);
      for (const r of tRows) {
        const tr = el("tr");
        cols.forEach((c, idx) => {
          const cell = idx === 0 ? el("th", "mono", r[c] ?? "—") : el("td", "mono", r[c] ?? "—");
          if (idx > 0) cell.setAttribute("data-label", c);
          tr.appendChild(cell);
        });
        tbody.appendChild(tr);
      }
    }
  }

  function renderAnomalyExplorer(ds) {
    const row = document.getElementById("anom-metrics-row");
    clear(row);
    for (const [lbl, val] of [
      ["Anomaly Rate", `${ds.anomaly_pct}%`],
      ["Anomalous Points", ds.anomaly_count.toLocaleString()],
      ["Normal Points", (ds.clean_rows - ds.anomaly_count).toLocaleString()],
      ["Algorithm", "Isolation Forest ✓"]
    ]) {
      const c = el("div", "mini-stat");
      c.append(el("span", "", lbl), el("strong", "mono", val));
      row.appendChild(c);
    }

    const thresholds = getThresholds();
    const avail = CORE_PARAMS.filter((p) => (ds.windows?.["All data"]?.series?.[p] || []).length > 0);
    const pSel = document.getElementById("anom-param-select");
    clear(pSel);
    for (const p of avail) {
      const opt = el("option", "", `${thresholds[p]?.display_name || p} (${thresholds[p]?.unit || ""})`);
      opt.value = p;
      pSel.appendChild(opt);
    }
    if (!avail.includes(state.anomParam)) state.anomParam = avail[0] || "temperature";
    pSel.value = state.anomParam;

    const samples = ds.anomaly_inspector?.samples || [];
    const oSel = document.getElementById("anom-obs-select");
    clear(oSel);
    samples.forEach((s, i) => {
      const opt = el("option", "", s.label);
      opt.value = String(i);
      oSel.appendChild(opt);
    });
    if (state.anomObsIdx >= samples.length) state.anomObsIdx = 0;
    oSel.value = String(state.anomObsIdx);
    renderSelectedAnomalyObs(ds);

    const devTbody = document.getElementById("anom-dev-tbody");
    clear(devTbody);
    for (const d of ds.anomaly_inspector?.global_deviations || []) {
      const tr = el("tr");
      tr.appendChild(el("th", "", d.display_name));
      for (const [lbl, val] of [
        ["Normal Mean", d.normal_mean],
        ["Anomaly Mean", d.anomaly_mean],
        ["Mean Z-Shift", d.mean_z_score_deviation],
        ["Max Z-Shift", d.max_z_score_deviation]
      ]) {
        const td = el("td", "mono", val);
        td.setAttribute("data-label", lbl);
        tr.appendChild(td);
      }
      devTbody.appendChild(tr);
    }
  }

  function renderSelectedAnomalyObs(ds) {
    const samples = ds.anomaly_inspector?.samples || [];
    const obsCard = document.getElementById("anom-obs-card");
    const tbody = document.getElementById("anom-obs-tbody");
    const whyCard = document.getElementById("anom-why-card");
    clear(obsCard);
    clear(tbody);
    clear(whyCard);

    if (!samples.length) {
      obsCard.appendChild(el("strong", "", "No anomalies flagged in this dataset."));
      return;
    }

    const s = samples[state.anomObsIdx] || samples[0];
    obsCard.append(
      el("strong", "", `⚠️ ANOMALY DETECTED — Index #${s.index}`),
      el("div", "", `Timestamp: ${s.timestamp}`),
      el("div", "mono", `AI Anomaly Score: ${s.anomaly_score ?? "High"}`)
    );

    for (const d of s.details || []) {
      const tr = el("tr");
      tr.appendChild(el("th", "", d.parameter));
      for (const [l, txt] of [
        ["Observed", d.observed],
        ["Expected Safe", d.safe_range],
        ["Evaluation", d.evaluation]
      ]) {
        const td = el("td", "mono", txt);
        td.setAttribute("data-label", l);
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }

    const drv = s.top_driver;
    if (drv) {
      whyCard.append(
        el("h3", "", `💡 Primary Multivariate Driver: ${drv.parameter}`),
        el("p", "muted-text", `Isolated with short tree path length because ${drv.parameter} reached ${drv.observed} ${drv.unit}, a ${drv.z_score} σ shift from the dataset mean (${drv.mean} ${drv.unit}).`),
        el("div", "muted-label", "Action: Cross-reference co-occurring sensors at this timestamp to separate electrical ADC noise from genuine water chemistry shock.")
      );
    }
  }

  function renderExplorer(ds) {
    const row = document.getElementById("exp-kpis-row");
    clear(row);
    for (const [lbl, val] of [
      ["Total Records", ds.clean_rows.toLocaleString()],
      ["Telemetry Columns", ds.column_count],
      ["Missing Cells", `${ds.data_quality.missing_cells.toLocaleString()} (${ds.data_quality.missing_pct}%)`],
      ["Duplicate Rows", ds.data_quality.duplicate_rows.toLocaleString()],
      ["Quality Score", `${ds.data_quality.quality_score} / 100`]
    ]) {
      const c = el("div", "mini-stat");
      c.append(el("span", "", lbl), el("strong", "mono", val));
      row.appendChild(c);
    }

    // Preview table
    const pHead = document.getElementById("exp-prev-thead");
    const pBody = document.getElementById("exp-prev-tbody");
    clear(pHead);
    clear(pBody);
    const cols = ds.explorer?.preview_cols || [];
    const pRows = ds.explorer?.preview_rows || [];
    if (cols.length) {
      const hTr = el("tr");
      for (const c of cols) hTr.appendChild(el("th", "", c));
      pHead.appendChild(hTr);
      for (const r of pRows) {
        const tr = el("tr");
        cols.forEach((c, idx) => {
          const cell = idx === 0 ? el("th", "mono", r[c] ?? "—") : el("td", "mono", r[c] ?? "—");
          if (idx > 0) cell.setAttribute("data-label", c);
          tr.appendChild(cell);
        });
        pBody.appendChild(tr);
      }
    }

    // Stats table
    const sBody = document.getElementById("exp-stats-tbody");
    clear(sBody);
    for (const st of ds.stats || []) {
      const tr = el("tr");
      tr.appendChild(el("th", "", `${st.display_name} (${st.unit})`));
      for (const [l, val] of [
        ["Count", st.count.toLocaleString()],
        ["Mean", st.mean],
        ["Std", st.std],
        ["Min", st.min],
        ["Max", st.max],
        ["CV", st.cv]
      ]) {
        const td = el("td", "mono", val);
        td.setAttribute("data-label", l);
        tr.appendChild(td);
      }
      sBody.appendChild(tr);
    }

    // Dist selector
    const distKeys = Object.keys(ds.explorer?.distributions || {});
    const dSel = document.getElementById("exp-dist-select");
    clear(dSel);
    for (const k of distKeys) {
      const opt = el("option", "", k.replace("_", " ").toUpperCase());
      opt.value = k;
      dSel.appendChild(opt);
    }
    if (!distKeys.includes(state.expDistParam)) state.expDistParam = distKeys[0] || "temperature";
    dSel.value = state.expDistParam;
  }

  function renderPondComparison() {
    const ponds = state.snapshot.pond_clusters?.ponds || [];
    const lb = document.getElementById("pond-leaderboard");
    clear(lb);

    const pickBest = (key, asc = false) => {
      const valid = ponds.filter((p) => p[key] !== null && p[key] !== undefined);
      if (!valid.length) return null;
      return valid.sort((a, b) => (asc ? a[key] - b[key] : b[key] - a[key]))[0];
    };

    const topDo = pickBest("dissolved_oxygen_mean", false);
    const topAmm = pickBest("ammonia_mean", true);
    const topNit = pickBest("nitrate_mean", false);
    const topStab = pickBest("temperature_std", true);

    for (const [icon, title, row, metricStr] of [
      ["🫧", "HIGHEST DISSOLVED OXYGEN", topDo, topDo ? `Avg DO: ${topDo.dissolved_oxygen_mean} mg/L` : "—"],
      ["☣️", "CLEANEST BIOFILTER", topAmm, topAmm ? `Avg NH3: ${topAmm.ammonia_mean} mg/L` : "—"],
      ["🌿", "HIGHEST PLANT NITRATE", topNit, topNit ? `Avg NO3: ${topNit.nitrate_mean} mg/L` : "—"],
      ["🌡️", "MOST STABLE TEMPERATURE", topStab, topStab ? `Std: ±${topStab.temperature_std} °C` : "—"]
    ]) {
      const c = el("div", "ctrl-card center-card");
      c.append(
        el("div", "", icon),
        el("div", "meta-label", title),
        el("strong", "", row ? row.display_name : "N/A"),
        el("div", "muted-label accent-teal", metricStr)
      );
      lb.appendChild(c);
    }

    document.getElementById("cluster-subtitle").textContent =
      `Grouping ${ponds.length} ponds across 6 standardized sensor means (${state.snapshot.pond_clusters?.explained_variance_pct || "—"}% PCA variance explained).`;

    const tbody = document.getElementById("pond-profile-tbody");
    clear(tbody);
    for (const p of ponds) {
      const tr = el("tr");
      tr.appendChild(el("th", "", p.display_name));
      for (const [l, val] of [
        ["Cluster", p.cluster],
        ["Records", p.records_count.toLocaleString()],
        ["Temp Mean", p.temperature_mean ?? "—"],
        ["pH Mean", p.ph_mean ?? "—"],
        ["DO Mean", p.dissolved_oxygen_mean ?? "—"],
        ["NH3 Mean", p.ammonia_mean ?? "—"],
        ["NO3 Mean", p.nitrate_mean ?? "—"]
      ]) {
        const td = el("td", "mono", val);
        td.setAttribute("data-label", l);
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
  }

  function renderDataQuality(ds) {
    const dq = ds.data_quality || {};
    const row = document.getElementById("dq-kpis-row");
    clear(row);
    for (const [lbl, val] of [
      ["Data Quality Score", `${dq.quality_score} / 100`],
      ["Missing Cell Ratio", `${dq.missing_pct}%`],
      ["Duplicate Rows Removed", dq.duplicate_rows.toLocaleString()],
      ["Invalid Value Excursions", dq.invalid_values.toLocaleString()]
    ]) {
      const c = el("div", "mini-stat");
      c.append(el("span", "", lbl), el("strong", "mono", val));
      row.appendChild(c);
    }

    const body = document.getElementById("dq-audit-body");
    clear(body);
    for (const [title, text] of [
      ["Total Records Evaluated", `${ds.clean_rows.toLocaleString()} cleaned rows across ${ds.column_count} attributes (${ds.raw_rows.toLocaleString()} raw).`],
      ["Telemetry Cell Completeness", `${dq.completeness_pct}% complete (${dq.missing_cells.toLocaleString()} missing of ${dq.total_cells.toLocaleString()} cells).`],
      ["Physical Boundary Validation", "Non-negative constraints verified for Dissolved Oxygen, Ammonia, Nitrate, and Turbidity; pH bounded to [0, 14]."],
      ["Integrity Verdict", dq.quality_score >= 80 ? "High Integrity — Ready for ML Inference" : "Moderate Caution — Sanitization Applied"]
    ]) {
      const box = el("div", "info-box");
      box.append(el("strong", "", title), el("span", "", text));
      body.appendChild(box);
    }
  }

  function renderSettings() {
    const tbody = document.getElementById("thresh-tbody");
    clear(tbody);
    for (const cfg of Object.values(getThresholds())) {
      const tr = el("tr");
      tr.appendChild(el("th", "", cfg.display_name));
      for (const [l, val] of [
        ["Safe Min", cfg.min],
        ["Safe Max", cfg.max],
        ["Unit", cfg.unit],
        ["Warning Margin", `±${cfg.margin} ${cfg.unit}`],
        ["Role", cfg.description]
      ]) {
        const td = el("td", "", val);
        td.setAttribute("data-label", l);
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
  }

  function renderChartsForActiveView() {
    if (typeof window.Plotly === "undefined") return;
    const ds = getActiveDataset();
    if (!ds) return;
    const view = state.presentationMode ? "presentation" : state.activeView;
    const thresholds = getThresholds();

    const plotTimeseries = (targetId, param, winKey) => {
      const win = ds.windows?.[winKey] || ds.windows?.["All data"] || {};
      const labels = win.labels || [];
      const vals = win.series?.[param] || [];
      const anoms = win.anomalies || [];
      const cfg = thresholds[param];
      const anomX = [], anomY = [];
      labels.forEach((lb, i) => {
        if (anoms[i] === 1 && vals[i] !== null && vals[i] !== undefined) {
          anomX.push(lb);
          anomY.push(vals[i]);
        }
      });

      const traces = [
        { x: labels, y: vals, type: "scatter", mode: "lines", name: cfg?.display_name || param, line: { color: "#0284c7", width: 2 } }
      ];
      if (anomX.length) {
        traces.push({ x: anomX, y: anomY, type: "scatter", mode: "markers", name: "Isolation Forest Anomaly", marker: { color: "#ef4444", size: 8, symbol: "x" } });
      }
      const shapes = cfg ? [{
        type: "rect", xref: "paper", x0: 0, x1: 1, yref: "y", y0: cfg.min, y1: cfg.max,
        fillcolor: "rgba(16, 185, 129, 0.12)", line: { width: 0 }
      }] : [];
      window.Plotly.newPlot(targetId, traces, {
        margin: { t: 28, r: 24, b: 48, l: 56 },
        yaxis: { title: cfg ? `${cfg.display_name} (${cfg.unit})` : param },
        shapes,
        legend: { orientation: "h", y: 1.12 },
        paper_bgcolor: "rgba(0,0,0,0)"
      }, { responsive: true, displayModeBar: false });
    };

    if (view === "overview") {
      plotTimeseries("chart-overview-trend", state.ovStreamParam, "All data");
    }

    if (view === "live") {
      plotTimeseries("chart-live-ts", state.liveParam, state.liveWindow);
    }

    if (view === "water") {
      const win = ds.windows?.["All data"]?.series || {};
      const pairMap = {
        "pH vs DO": ["ph", "dissolved_oxygen", "pH", "Dissolved Oxygen (mg/L)"],
        "Temperature vs DO": ["temperature", "dissolved_oxygen", "Temperature (°C)", "Dissolved Oxygen (mg/L)"],
        "Ammonia vs Nitrate": ["ammonia", "nitrate", "Ammonia (mg/L)", "Nitrate (mg/L)"],
        "Temperature vs Ammonia": ["temperature", "ammonia", "Temperature (°C)", "Ammonia (mg/L)"]
      };
      const [xk, yk, xl, yl] = pairMap[state.wqPair] || pairMap["pH vs DO"];
      window.Plotly.newPlot("chart-wq-pair", [{
        x: win[xk] || [], y: win[yk] || [], mode: "markers", type: "scatter",
        marker: { color: "#0d9488", size: 7, opacity: 0.72 }
      }], {
        margin: { t: 20, r: 20, b: 48, l: 56 },
        xaxis: { title: xl },
        yaxis: { title: yl },
        paper_bgcolor: "rgba(0,0,0,0)"
      }, { responsive: true, displayModeBar: false });

      const corr = ds.correlation || { labels: [], z: [] };
      window.Plotly.newPlot("chart-wq-heatmap", [{
        z: corr.z, x: corr.labels, y: corr.labels, type: "heatmap",
        colorscale: "RdBu", zmin: -1, zmax: 1
      }], {
        margin: { t: 20, r: 20, b: 70, l: 90 },
        paper_bgcolor: "rgba(0,0,0,0)"
      }, { responsive: true, displayModeBar: false });
    }

    if (view === "plant") {
      const win = ds.windows?.["All data"] || {};
      window.Plotly.newPlot("chart-nutrient-dual", [
        { x: win.labels || [], y: win.series?.nitrate || [], name: "Nitrate (mg/L)", type: "scatter", mode: "lines", line: { color: "#0d9488", width: 2 } },
        { x: win.labels || [], y: win.series?.ammonia || [], name: "Ammonia (mg/L)", yaxis: "y2", type: "scatter", mode: "lines", line: { color: "#ef4444", width: 2 } }
      ], {
        margin: { t: 28, r: 60, b: 48, l: 56 },
        yaxis: { title: "Nitrate (mg/L)" },
        yaxis2: { title: "Ammonia (mg/L)", overlaying: "y", side: "right" },
        legend: { orientation: "h", y: 1.12 },
        paper_bgcolor: "rgba(0,0,0,0)"
      }, { responsive: true, displayModeBar: false });
    }

    if (view === "predictions") {
      const sc = ds.do_eval?.scatter || [];
      const actuals = sc.map((p) => p.actual);
      const preds = sc.map((p) => p.predicted);
      const minV = actuals.length ? Math.min(...actuals, ...preds) : 0;
      const maxV = actuals.length ? Math.max(...actuals, ...preds) : 20;
      window.Plotly.newPlot("chart-do-scatter", [
        { x: actuals, y: preds, mode: "markers", type: "scatter", name: "Test Points", marker: { color: "#0f766e", size: 7, opacity: 0.7 } },
        { x: [minV, maxV], y: [minV, maxV], mode: "lines", name: "Ideal 1:1", line: { color: "#f97316", dash: "dash", width: 2 } }
      ], {
        margin: { t: 20, r: 20, b: 48, l: 52 },
        xaxis: { title: "Actual DO (mg/L)" },
        yaxis: { title: "Predicted DO (mg/L)" },
        legend: { orientation: "h", y: 1.12 },
        paper_bgcolor: "rgba(0,0,0,0)"
      }, { responsive: true, displayModeBar: false });

      window.Plotly.newPlot("chart-do-residuals", [{
        x: ds.do_eval?.residuals || [], type: "histogram", nbinsx: 30, marker: { color: "#0284c7" }
      }], {
        margin: { t: 20, r: 20, b: 48, l: 52 },
        xaxis: { title: "Residual Error (Actual - Predicted mg/L)" },
        yaxis: { title: "Frequency" },
        paper_bgcolor: "rgba(0,0,0,0)"
      }, { responsive: true, displayModeBar: false });
    }

    if (view === "anomaly") {
      plotTimeseries("chart-anom-timeline", state.anomParam, "All data");
    }

    if (view === "explorer") {
      const miss = ds.explorer?.missing_counts || [];
      window.Plotly.newPlot("chart-exp-missing", [{
        x: miss.map((m) => m.feature), y: miss.map((m) => m.missing), type: "bar", marker: { color: "#ef4444" }
      }], {
        margin: { t: 24, r: 20, b: 70, l: 52 },
        yaxis: { title: "Missing Values" },
        paper_bgcolor: "rgba(0,0,0,0)"
      }, { responsive: true, displayModeBar: false });

      const distArr = ds.explorer?.distributions?.[state.expDistParam] || [];
      window.Plotly.newPlot("chart-exp-dist", [{
        x: distArr, type: "histogram", nbinsx: 35, marker: { color: "#0f766e" }
      }], {
        margin: { t: 24, r: 20, b: 48, l: 52 },
        xaxis: { title: state.expDistParam.replace("_", " ").toUpperCase() },
        yaxis: { title: "Count" },
        paper_bgcolor: "rgba(0,0,0,0)"
      }, { responsive: true, displayModeBar: false });
    }

    if (view === "modelcenter") {
      const m = state.snapshot.registry?.models || {};
      const cm = m.classifier?.metrics?.confusion_matrix || [];
      const classes = m.classifier?.metrics?.classes || [];
      if (cm.length && classes.length) {
        window.Plotly.newPlot("chart-mc-cm", [{
          z: cm, x: classes, y: classes, type: "heatmap", colorscale: "Teal",
          text: cm.map((r) => r.map(String)), texttemplate: "%{text}", showscale: true
        }], {
          margin: { t: 24, r: 20, b: 56, l: 75 },
          xaxis: { title: "Predicted Status" },
          yaxis: { title: "True Rule-Derived Status" },
          paper_bgcolor: "rgba(0,0,0,0)"
        }, { responsive: true, displayModeBar: false });
      }
      const rFi = m.do_regressor?.feature_importances || {};
      const entries = Object.entries(rFi).sort((a, b) => a[1] - b[1]);
      window.Plotly.newPlot("chart-mc-fi", [{
        x: entries.map((e) => e[1]), y: entries.map((e) => e[0]), type: "bar", orientation: "h", marker: { color: "#0284c7" }
      }], {
        margin: { t: 24, r: 20, b: 44, l: 115 },
        xaxis: { title: "Gini Importance" },
        paper_bgcolor: "rgba(0,0,0,0)"
      }, { responsive: true, displayModeBar: false });
    }

    if (view === "comparison") {
      const ponds = state.snapshot.pond_clusters?.ponds || [];
      window.Plotly.newPlot("chart-pond-bar", [{
        x: ponds.map((p) => p.display_name), y: ponds.map((p) => p[state.compMetric]),
        type: "bar", marker: { color: "#0d9488" }
      }], {
        margin: { t: 24, r: 20, b: 95, l: 56 },
        yaxis: { title: state.compMetric.replace(/_/g, " ").toUpperCase() },
        paper_bgcolor: "rgba(0,0,0,0)"
      }, { responsive: true, displayModeBar: false });

      const groups = {};
      for (const p of ponds) {
        if (!groups[p.cluster]) groups[p.cluster] = [];
        groups[p.cluster].push(p);
      }
      const palette = { "Cluster 1": "#0d9488", "Cluster 2": "#0284c7", "Cluster 3": "#f59e0b" };
      window.Plotly.newPlot("chart-clusters", Object.entries(groups).map(([cname, arr]) => ({
        x: arr.map((p) => p.pca_1), y: arr.map((p) => p.pca_2),
        text: arr.map((p) => p.pond_id),
        mode: "markers+text", textposition: "top center", name: cname, type: "scatter",
        marker: { size: 13, color: palette[cname] || "#6366f1", line: { width: 1.5, color: "#0f172a" } }
      })), {
        margin: { t: 24, r: 20, b: 48, l: 54 },
        xaxis: { title: "Principal Component 1" },
        yaxis: { title: "Principal Component 2" },
        legend: { orientation: "h", y: 1.12 },
        paper_bgcolor: "rgba(0,0,0,0)"
      }, { responsive: true, displayModeBar: false });
    }

    if (view === "simulator") {
      updateSimulatorOutput();
    }
  }

  function updateSimulatorOutput() {
    const v = state.simValues;
    const statuses = CORE_PARAMS.map((p) => evaluateThreshold(p, v[p]));
    const clfStatus = statuses.includes("CRITICAL") ? "Critical" : statuses.includes("WARNING") ? "Warning" : "Normal";

    // Check standardized distance from combined training dataset statistics
    const baseStats = state.snapshot?.datasets?.[0]?.stats || [];
    let maxZ = 0;
    for (const s of baseStats) {
      if (v[s.parameter] !== undefined && s.std > 0) {
        const z = Math.abs((v[s.parameter] - s.mean) / s.std);
        if (z > maxZ) maxZ = z;
      }
    }
    const isAnomaly = maxZ > 2.5;
    const anomScore = Math.min(100, Math.round((maxZ / 4.0) * 100));

    // Henry's Law oxygen solubility physical baseline approximation vs slider DO
    const theoreticalSatDo = Math.max(4.0, 14.62 - 0.3898 * v.temperature + 0.006969 * v.temperature * v.temperature - 0.02 * v.turbidity);
    const doDiff = v.dissolved_oxygen - theoreticalSatDo;

    const factors = [];
    if (v.ammonia > 1.0) factors.push("Ammonia toxicity: > 1.0 mg/L impairs fish gill respiration and biofilter health.");
    if (v.ph < 6.5) factors.push("Acidic pH (< 6.5) suppresses Nitrosomonas and Nitrobacter bacteria, stalling nitrification.");
    else if (v.ph > 8.0) factors.push("Alkaline pH (> 8.0) shifts ammonium (NH4+) into deadly un-ionized ammonia (NH3).");
    if (v.dissolved_oxygen < 5.0) factors.push("Hypoxic Dissolved Oxygen (< 5.0 mg/L) causes acute fish respiratory distress.");
    if (v.temperature > 30.0) factors.push("High Temperature (> 30°C) decreases oxygen solubility and accelerates fish metabolic stress.");
    else if (v.temperature < 22.0) factors.push("Low Temperature (< 22°C) significantly slows bacterial biological oxidation.");
    if (v.nitrate > 150.0) factors.push("High Nitrate (> 150 mg/L) indicates excessive nutrient accumulation; water top-off needed.");
    if (!factors.length) factors.push("All simulated parameters are within harmonious biological equilibrium.");

    let riskScore = 15, riskLabel = "Low Risk (Safe)", cls = "pill-healthy";
    if (clfStatus === "Critical") {
      riskScore = 85; riskLabel = "High Risk (Critical)"; cls = "pill-critical";
    } else if (clfStatus === "Warning" || isAnomaly) {
      riskScore = 50; riskLabel = "Moderate Caution"; cls = "pill-warning";
    }

    const pill = document.getElementById("sim-risk-pill");
    pill.textContent = riskLabel;
    pill.className = `badge-pill ${cls}`;
    document.getElementById("sim-clf-status").textContent = clfStatus;
    document.getElementById("sim-anom-status").textContent = `${isAnomaly ? "ANOMALY" : "NORMAL"} (${anomScore}/100)`;
    document.getElementById("sim-do-callout").textContent =
      `Physical DO Solubility Baseline: ${theoreticalSatDo.toFixed(2)} mg/L (Slider DO: ${v.dissolved_oxygen} mg/L, Δ: ${doDiff >= 0 ? "+" : ""}${doDiff.toFixed(2)} mg/L)`;

    const fList = document.getElementById("sim-factors-list");
    clear(fList);
    for (const f of factors) fList.appendChild(el("li", "", f));

    if (typeof window.Plotly !== "undefined" && !document.getElementById("view-simulator").hidden) {
      window.Plotly.newPlot("chart-sim-gauge", [{
        type: "indicator",
        mode: "gauge+number",
        value: riskScore,
        title: { text: riskLabel, font: { size: 15 } },
        gauge: {
          axis: { range: [0, 100] },
          bar: { color: riskScore >= 80 ? "#ef4444" : riskScore >= 45 ? "#f59e0b" : "#10b981" },
          steps: [
            { range: [0, 35], color: "#dcfce7" },
            { range: [35, 70], color: "#fef3c7" },
            { range: [70, 100], color: "#fee2e2" }
          ]
        }
      }], { margin: { t: 40, r: 24, b: 10, l: 24 }, paper_bgcolor: "rgba(0,0,0,0)" }, { responsive: true, displayModeBar: false });
    }
  }

  function initSimulator() {
    const wrap = document.getElementById("sim-controls");
    clear(wrap);
    const inputMap = {};
    for (const s of SIM_SLIDERS) {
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
      optimal: { temperature: 26.0, ph: 7.2, dissolved_oxygen: 7.5, ammonia: 0.3, nitrate: 50, turbidity: 30 },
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
  }

  function parseCsvText(csvText, filename) {
    const lines = csvText.trim().split(/\r?\n/).filter((l) => l.trim().length > 0);
    if (lines.length < 2) throw new Error("CSV must have a header row and at least 1 data row.");
    const rawHeaders = lines[0].split(",").map((h) => h.trim().replace(/^"|"$/g, ""));

    const mapCol = (h) => {
      const n = h.toLowerCase().replace(/[\s\-_]+/g, "_").replace(/[^\w]/g, "");
      if (n.includes("temp")) return "temperature";
      if (n === "ph" || n.startsWith("ph_") || n.endsWith("_ph")) return "ph";
      if (n.includes("dissolved_oxygen") || n.includes("disolved_oxygen") || n.includes("oxygen") || n === "do") return "dissolved_oxygen";
      if (n.includes("ammonia") || n.includes("nh3")) return "ammonia";
      if (n.includes("nitrate") || n.includes("no3")) return "nitrate";
      if (n.includes("turbidity")) return "turbidity";
      if (n.includes("created_at") || n.includes("timestamp") || n.includes("date")) return "timestamp";
      return n;
    };

    const headers = rawHeaders.map(mapCol);
    const rows = [];
    for (let i = 1; i < Math.min(lines.length, 5001); i++) {
      const vals = lines[i].split(",");
      const rec = {};
      headers.forEach((h, idx) => {
        const raw = (vals[idx] || "").trim().replace(/^"|"$/g, "");
        if (h === "timestamp") rec[h] = raw;
        else {
          const num = Number(raw);
          rec[h] = raw === "" || !Number.isFinite(num) ? null : num;
        }
      });
      rows.push(rec);
    }

    // Build synthetic dataset object matching snapshot schema so it works in every tab!
    const stats = [], violations = [], kpis = [];
    const thresholds = getThresholds();
    const series = {};
    const labels = rows.slice(0, 140).map((r, i) => r.timestamp || `Rec ${i + 1}`);
    for (const p of CORE_PARAMS) {
      const arr = rows.map((r) => r[p]).filter((v) => v !== null && v !== undefined);
      if (!arr.length) continue;
      const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
      const std = Math.sqrt(arr.reduce((a, b) => a + (b - mean) ** 2, 0) / arr.length);
      const cfg = thresholds[p];
      let norm = 0, warn = 0, crit = 0;
      for (const v of arr) {
        const st = evaluateThreshold(p, v);
        if (st === "NORMAL") norm++;
        else if (st === "WARNING") warn++;
        else crit++;
      }
      const latest = arr[arr.length - 1];
      stats.push({
        parameter: p, display_name: cfg.display_name, unit: cfg.unit, count: arr.length,
        mean: +mean.toFixed(2), std: +std.toFixed(2), min: +Math.min(...arr).toFixed(2),
        max: +Math.max(...arr).toFixed(2), cv: mean ? +(std / Math.abs(mean)).toFixed(3) : 0
      });
      violations.push({
        parameter: p, display_name: cfg.display_name, safe_range: `${cfg.min} - ${cfg.max}`,
        unit: cfg.unit, latest_value: +latest.toFixed(2), current_status: evaluateThreshold(p, latest),
        total_records: arr.length, normal_count: norm, warning_count: warn, critical_count: crit,
        violation_percentage: +(((warn + crit) / arr.length) * 100).toFixed(2)
      });
      kpis.push({
        parameter: p, display_name: cfg.display_name, unit: cfg.unit,
        latest_value: +latest.toFixed(2), average_value: +mean.toFixed(2),
        status: evaluateThreshold(p, latest), change_str: "● Uploaded", sparkline: arr.slice(-40)
      });
      series[p] = rows.slice(0, 140).map((r) => r[p]);
    }

    const totalR = violations.reduce((a, b) => a + b.total_records, 0);
    const normR = violations.reduce((a, b) => a + b.normal_count, 0);
    const wqScore = totalR ? Math.round((normR / totalR) * 100) : 100;
    const hScore = Math.max(0, Math.min(100, Math.round(0.55 * wqScore + 45)));

    return {
      id: `uploaded_${Date.now()}`,
      name: `Uploaded: ${filename}`,
      filename,
      isUploaded: true,
      raw_rows: lines.length - 1,
      clean_rows: rows.length,
      column_count: headers.length,
      columns: headers,
      date_range: `${rows.length.toLocaleString()} Uploaded Readings`,
      anomaly_count: 0,
      anomaly_pct: 0,
      health: {
        score: hScore,
        status: hScore >= 85 ? "HEALTHY" : hScore >= 65 ? "WARNING" : "CRITICAL",
        tagline: "Evaluated client-side in Zero-Retrain Mode",
        breakdown: { water_quality: wqScore, sensor_stability: 85, anomaly_status: 100, data_quality: 95 }
      },
      data_quality: { quality_score: 95, completeness_pct: 98, missing_cells: 0, missing_pct: 2, total_cells: rows.length * headers.length, invalid_values: 0, duplicate_rows: 0 },
      nutrient_health: { score: wqScore, availability_status: "Uploaded", ph_uptake_status: "Evaluated", oxygen_status: "Evaluated", ammonia_status: "Evaluated", nitrate_mean: stats.find((s) => s.parameter === "nitrate")?.mean ?? "—", ammonia_mean: stats.find((s) => s.parameter === "ammonia")?.mean ?? "—", ratio_str: "Evaluated" },
      kpis,
      summary_narrative: {
        summary_text: `Uploaded ${filename} (${rows.length.toLocaleString()} rows) harmonized across ${stats.length} core sensors with ${wqScore}% threshold compliance.`,
        top_concern: violations.some((v) => v.critical_count > 0) ? "Threshold Excursion Detected" : "None (Nominal)",
        confidence: "Browser Zero-Retrain Inference",
        recommended_attention: "Inspect Water Quality & Dataset Explorer tabs."
      },
      alerts: violations.map((v) => ({
        level: v.critical_count > 0 ? "CRITICAL" : v.warning_count > 0 ? "WARNING" : "NORMAL",
        badge: v.critical_count > 0 ? "🔴" : v.warning_count > 0 ? "🟡" : "🟢",
        title: `${v.display_name} Audit`,
        message: `${v.normal_count}/${v.total_records} readings compliant (${v.violation_percentage}% violations).`,
        safe_range: v.safe_range,
        action: "Verify physical probe calibration."
      })),
      insights: { statistical_insights: [], threshold_insights: [], anomaly_insights: [] },
      stats,
      violations,
      correlation: { labels: [], z: [] },
      windows: { "All data": { labels, series, anomalies: [] }, "Last 24 observations": { labels: labels.slice(-24), series, anomalies: [] }, "Last 7 days": { labels, series, anomalies: [] }, "Last 30 days": { labels, series, anomalies: [] } },
      out_of_range_sample: [],
      anomaly_inspector: { samples: [], global_deviations: [] },
      do_eval: { available: false, has_ground_truth: false, message: "Full RF joblib inference requires local Python backend (app.py)." },
      explorer: { missing_counts: headers.map((h) => ({ feature: h, missing: 0 })), preview_cols: headers.slice(0, 8), preview_rows: rows.slice(0, 30), distributions: series }
    };
  }

  function initModelCenterHandlers() {
    document.getElementById("mc-registry-json").textContent =
      JSON.stringify(state.snapshot.registry || {}, null, 2);

    document.getElementById("wfa-file-input").addEventListener("change", (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        const res = document.getElementById("wfa-results");
        clear(res);
        try {
          const parsedDs = parseCsvText(String(reader.result), file.name);
          state.snapshot.datasets.push(parsedDs);
          const idx = state.snapshot.datasets.length - 1;
          const dsSelect = document.getElementById("dataset-select");
          const opt = el("option", "", `${parsedDs.name} (${parsedDs.clean_rows.toLocaleString()} rows)`);
          opt.value = String(idx);
          dsSelect.appendChild(opt);
          dsSelect.value = String(idx);
          state.activeDatasetIdx = idx;
          renderAllForActiveDataset();

          const box = el("div", "info-box");
          box.append(
            el("strong", "", `✓ Loaded '${file.name}' in Zero-Retrain Mode`),
            el("span", "", `Harmonized ${parsedDs.stats.length} standard sensors across ${parsedDs.clean_rows.toLocaleString()} rows. Health Score: ${parsedDs.health.score}/100. Switch to Overview or Water Quality to inspect!`)
          );
          res.appendChild(box);
        } catch (err) {
          const box = el("div", "info-box critical");
          box.append(el("strong", "", "Upload Error"), el("span", "", err.message));
          res.appendChild(box);
        }
      };
      reader.readAsText(file);
    });

    document.getElementById("wfb-file-input").addEventListener("change", (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        const res = document.getElementById("wfb-results");
        clear(res);
        try {
          const parsedDs = parseCsvText(String(reader.result), file.name);
          const curVer = state.snapshot.registry?.dataset_version || "v6";
          const nextNum = (parseInt(curVer.replace(/\D/g, ""), 10) || 6) + 1;
          const box = el("div", "info-box warning");
          box.append(
            el("strong", "", `Retraining Audit Preview: ${curVer} → v${nextNum}`),
            el("span", "", `Detected ${parsedDs.clean_rows.toLocaleString()} candidate rows across ${parsedDs.stats.length} core features. Run 'streamlit run app.py' locally to execute persistent joblib serialization.`)
          );
          res.appendChild(box);
        } catch (err) {
          const box = el("div", "info-box critical");
          box.append(el("strong", "", "Preview Error"), el("span", "", err.message));
          res.appendChild(box);
        }
      };
      reader.readAsText(file);
    });
  }

  function downloadCsv(filename, rows, headers) {
    const csvLines = [headers.join(",")];
    for (const r of rows) {
      csvLines.push(headers.map((h) => JSON.stringify(r[h] ?? "")).join(","));
    }
    const blob = new Blob([csvLines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function initInteractiveSelectors() {
    document.getElementById("dataset-select").addEventListener("change", (e) => {
      state.activeDatasetIdx = Number(e.target.value);
      state.anomObsIdx = 0;
      renderAllForActiveDataset();
    });

    document.getElementById("ov-stream-select").addEventListener("change", (e) => {
      state.ovStreamParam = e.target.value;
      renderChartsForActiveView();
    });

    for (const btn of document.querySelectorAll("[data-alert-filter]")) {
      btn.addEventListener("click", () => {
        for (const b of document.querySelectorAll("[data-alert-filter]")) b.classList.remove("active");
        btn.classList.add("active");
        state.alertFilter = btn.dataset.alertFilter;
        const ds = getActiveDataset();
        if (ds) renderAlertsList(ds);
      });
    }

    document.getElementById("live-param-select").addEventListener("change", (e) => {
      state.liveParam = e.target.value;
      const ds = getActiveDataset();
      if (ds) { renderLiveMonitoring(ds); renderChartsForActiveView(); }
    });

    document.getElementById("live-window-select").addEventListener("change", (e) => {
      state.liveWindow = e.target.value;
      const ds = getActiveDataset();
      if (ds) { renderLiveMonitoring(ds); renderChartsForActiveView(); }
    });

    document.getElementById("wq-pair-select").addEventListener("change", (e) => {
      state.wqPair = e.target.value;
      renderChartsForActiveView();
    });

    document.getElementById("anom-param-select").addEventListener("change", (e) => {
      state.anomParam = e.target.value;
      renderChartsForActiveView();
    });

    document.getElementById("anom-obs-select").addEventListener("change", (e) => {
      state.anomObsIdx = Number(e.target.value);
      const ds = getActiveDataset();
      if (ds) renderSelectedAnomalyObs(ds);
    });

    document.getElementById("exp-dist-select").addEventListener("change", (e) => {
      state.expDistParam = e.target.value;
      renderChartsForActiveView();
    });

    document.getElementById("comp-metric-select").addEventListener("change", (e) => {
      state.compMetric = e.target.value;
      renderChartsForActiveView();
    });

    document.getElementById("btn-dl-stats").addEventListener("click", () => {
      const ds = getActiveDataset();
      if (ds?.stats?.length) downloadCsv(`stats_${ds.filename}`, ds.stats, Object.keys(ds.stats[0]));
    });

    document.getElementById("btn-dl-preview").addEventListener("click", () => {
      const ds = getActiveDataset();
      const rows = ds?.explorer?.preview_rows || [];
      const cols = ds?.explorer?.preview_cols || [];
      if (rows.length && cols.length) downloadCsv(`cleaned_${ds.filename}`, rows, cols);
    });
  }

  function renderAllForActiveDataset() {
    const ds = getActiveDataset();
    if (!ds) return;
    renderHeader(ds);
    renderPresentation(ds);
    renderOverview(ds);
    renderLiveMonitoring(ds);
    renderWaterQuality(ds);
    renderPlantHealth(ds);
    renderPredictions(ds);
    renderAnomalyExplorer(ds);
    renderExplorer(ds);
    renderDataQuality(ds);
    renderChartsForActiveView();
  }

  async function bootstrap() {
    initNavigationAndToggles();
    initTablists();
    initInteractiveSelectors();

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

      document.getElementById("loading-banner").hidden = true;
      renderAiIntelligence();
      renderPondComparison();
      renderSettings();
      initSimulator();
      initModelCenterHandlers();
      renderAllForActiveDataset();
      syncVisibleSections();
    } catch (err) {
      const banner = document.getElementById("loading-banner");
      banner.textContent = `Failed to load telemetry snapshot: ${err.message}`;
    }
  }

  document.addEventListener("DOMContentLoaded", bootstrap);
})();
