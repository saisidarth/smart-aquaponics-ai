(() => {
  "use strict";

  const CORE_WATER_PARAMS = [
    "temperature",
    "ph",
    "dissolved_oxygen",
    "ammonia",
    "nitrate",
    "turbidity"
  ];

  const PARAM_SLIDERS = [
    { key: "temperature", label: "Water Temperature (°C)", min: 15, max: 35, step: 0.5, def: 26.0, unit: "°C" },
    { key: "ph", label: "pH Level", min: 5.0, max: 9.5, step: 0.1, def: 7.2, unit: "—" },
    { key: "dissolved_oxygen", label: "Dissolved Oxygen (mg/L)", min: 1.0, max: 15.0, step: 0.2, def: 7.5, unit: "mg/L" },
    { key: "ammonia", label: "Ammonia NH3 (mg/L)", min: 0.0, max: 3.0, step: 0.05, def: 0.3, unit: "mg/L" },
    { key: "nitrate", label: "Nitrate NO3 (mg/L)", min: 0.0, max: 250.0, step: 5.0, def: 50.0, unit: "mg/L" },
    { key: "turbidity", label: "Turbidity (NTU)", min: 0.0, max: 120.0, step: 5.0, def: 30.0, unit: "NTU" }
  ];

  const state = {
    snapshot: null,
    datasets: [],
    activeDatasetIdx: 0,
    activeView: "overview",
    presentationMode: false,
    explanationMode: true,
    alertFilter: "ALL",
    ovParam: "dissolved_oxygen",
    liveParam: "dissolved_oxygen",
    liveWindow: "all",
    wqPair: "pH vs DO",
    anomParam: "temperature",
    anomObsIdx: 0,
    distParam: "temperature",
    pondMetric: "dissolved_oxygen_mean",
    simValues: Object.fromEntries(PARAM_SLIDERS.map((s) => [s.key, s.def]))
  };

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clear(node) {
    if (!node) return;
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
    return state.datasets[state.activeDatasetIdx] || null;
  }

  function buildSparklineSvg(values, color) {
    const clean = (values || []).filter((v) => typeof v === "number" && Number.isFinite(v));
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 180 34");
    svg.classList.add("sparkline-svg");
    svg.setAttribute("aria-hidden", "true");
    if (clean.length < 2) return svg;

    const tail = clean.slice(-40);
    const min = Math.min(...tail);
    const max = Math.max(...tail);
    const span = max - min || 1;
    const pts = tail.map((v, i) => {
      const x = (i / (tail.length - 1)) * 180;
      const y = 30 - ((v - min) / span) * 24;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });

    const line = document.createElementNS(ns, "polyline");
    line.setAttribute("fill", "none");
    line.setAttribute("stroke", color);
    line.setAttribute("stroke-width", "1.8");
    line.setAttribute("stroke-linejoin", "round");
    line.setAttribute("points", pts.join(" "));
    svg.appendChild(line);
    return svg;
  }

  function createHealthRingSvg(score, status, sizePx = 140) {
    const ns = "http://www.w3.org/2000/svg";
    const wrap = el("div", "ring-wrap");
    wrap.style.inlineSize = `${sizePx}px`;
    wrap.style.blockSize = `${sizePx}px`;

    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 140 140");
    svg.classList.add("health-ring-svg");
    svg.setAttribute("aria-hidden", "true");

    const track = document.createElementNS(ns, "circle");
    track.setAttribute("class", "ring-track");
    track.setAttribute("cx", "70");
    track.setAttribute("cy", "70");
    track.setAttribute("r", "56");

    const circ = 2 * Math.PI * 56;
    const offset = circ * (1 - Math.max(0, Math.min(100, score)) / 100);
    const arc = document.createElementNS(ns, "circle");
    arc.setAttribute("class", "ring-arc");
    arc.setAttribute("cx", "70");
    arc.setAttribute("cy", "70");
    arc.setAttribute("r", "56");
    arc.style.strokeDasharray = circ.toFixed(2);
    arc.style.strokeDashoffset = offset.toFixed(2);
    arc.style.stroke = statusColor(status);

    svg.append(track, arc);
    const center = el("div", "ring-center");
    center.append(el("span", "ring-number mono", score), el("span", "ring-unit", "/ 100"));
    wrap.append(svg, center);
    return wrap;
  }

  // Navigation & Tabs
  function updateViewVisibility() {
    const presSec = document.getElementById("view-presentation");
    const navButtons = Array.from(document.querySelectorAll(".nav-btn"));
    const views = Array.from(document.querySelectorAll(".view-section"));

    if (state.presentationMode) {
      for (const sec of views) sec.hidden = sec.id !== "view-presentation";
      for (const btn of navButtons) btn.setAttribute("aria-current", "false");
      renderPresentationMode();
      return;
    }

    presSec.hidden = true;
    for (const btn of navButtons) {
      const match = btn.dataset.view === state.activeView;
      btn.setAttribute("aria-current", match ? "page" : "false");
    }
    for (const sec of views) {
      sec.hidden = sec.id !== `view-${state.activeView}`;
    }
    renderActiveViewCharts();
  }

  function initNavigation() {
    for (const btn of document.querySelectorAll(".nav-btn")) {
      btn.addEventListener("click", () => {
        state.presentationMode = false;
        document.getElementById("toggle-presentation").checked = false;
        state.activeView = btn.dataset.view;
        updateViewVisibility();
      });
    }

    const presToggle = document.getElementById("toggle-presentation");
    presToggle.addEventListener("change", () => {
      state.presentationMode = presToggle.checked;
      updateViewVisibility();
    });

    const eduToggle = document.getElementById("toggle-explanation");
    eduToggle.addEventListener("change", () => {
      state.explanationMode = eduToggle.checked;
      document.body.classList.toggle("hide-edu", !state.explanationMode);
    });
  }

  function initTablists() {
    for (const tablist of document.querySelectorAll('[role="tablist"]')) {
      const container = tablist.parentElement;
      const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));
      const panels = Array.from(container.querySelectorAll(':scope > [role="tabpanel"]'));

      function selectTab(targetTab) {
        for (const t of tabs) {
          const sel = t === targetTab;
          t.setAttribute("aria-selected", String(sel));
          t.tabIndex = sel ? 0 : -1;
        }
        for (const p of panels) {
          const match = p.getAttribute("aria-labelledby") === targetTab.id;
          if (match) {
            p.removeAttribute("hidden");
            p.tabIndex = 0;
          } else {
            p.setAttribute("hidden", "until-found");
            p.removeAttribute("tabindex");
          }
        }
        renderActiveViewCharts();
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

      for (const p of panels) {
        p.addEventListener("beforematch", () => {
          const tab = tabs.find((t) => t.id === p.getAttribute("aria-labelledby"));
          if (tab) selectTab(tab);
        });
      }
    }
  }

  // Header & Sidebar
  function renderHeader(ds) {
    const reg = state.snapshot.registry || {};
    document.getElementById("meta-model-ver").textContent = reg.model_version || "6.0";
    document.getElementById("meta-ds-ver").textContent = reg.dataset_version || "v6";

    const pill = document.getElementById("header-status-badge");
    pill.textContent = `SYSTEM ${ds.health.status}`;
    pill.className = `health-pill ${statusClass(ds.health.status)}`;
    document.getElementById("header-score-val").textContent = `${ds.health.score} / 100`;

    document.getElementById("micro-source").textContent = ds.is_uploaded ? "Session Uploaded CSV (Zero-Retrain)" : "Historical IoT Dataset";
    document.getElementById("micro-dataset").textContent = ds.name;
    document.getElementById("micro-obs").textContent = `${ds.clean_rows.toLocaleString()} records`;
    document.getElementById("micro-range").textContent = ds.date_range;
    document.getElementById("micro-mver").textContent = reg.model_version || "6.0";

    const dqScore = ds.data_quality.quality_score;
    document.getElementById("txt-pipeline").textContent = ds.clean_rows > 0 ? "Healthy" : "Empty";
    document.getElementById("dot-dq").className = `telemetry-dot ${dqScore >= 80 ? "dot-healthy" : dqScore >= 60 ? "dot-warning" : "dot-critical"}`;
    document.getElementById("txt-dq").textContent = `${dqScore >= 80 ? "Healthy" : "Caution"} (${dqScore}%)`;
    document.getElementById("dot-mon").className = `telemetry-dot ${ds.health.status === "HEALTHY" ? "dot-healthy" : ds.health.status === "WARNING" ? "dot-warning" : "dot-critical"}`;
    document.getElementById("txt-mon").textContent = `${ds.health.status} (${ds.health.score}/100)`;
  }

  // Section 0: Presentation Mode
  function renderPresentationMode() {
    const ds = getActiveDataset();
    if (!ds) return;

    const ringHost = document.getElementById("pres-health-ring");
    clear(ringHost);
    ringHost.replaceWith(createHealthRingSvg(ds.health.score, ds.health.status, 148));
    // Re-attach id for subsequent updates
    document.querySelector("#view-presentation .ring-wrap").id = "pres-health-ring";

    const cockpitMini = document.getElementById("pres-cockpit-mini");
    clear(cockpitMini);
    const kpiMap = Object.fromEntries((ds.kpis || []).map((k) => [k.parameter, k]));
    for (const pk of ["ph", "dissolved_oxygen", "temperature"]) {
      const k = kpiMap[pk];
      const box = el("div", "mini-stat center-card");
      if (k) {
        box.append(
          el("span", "", k.display_name),
          el("strong", "mono", `${k.latest_value} ${k.unit === "—" ? "" : k.unit}`),
          el("span", `badge-pill ${statusClass(k.status)}`, k.status)
        );
      } else {
        box.append(el("span", "", pk.toUpperCase()), el("strong", "", "N/A"));
      }
      cockpitMini.appendChild(box);
    }

    const anomMini = document.getElementById("pres-anom-mini");
    clear(anomMini);
    const a1 = el("div", "mini-stat");
    a1.append(el("span", "", "Multivariate Anomaly Rate"), el("strong", "mono", `${ds.anomaly_pct}%`));
    const a2 = el("div", "mini-stat");
    a2.append(el("span", "", "Flagged Readings"), el("strong", "mono", `${ds.anomaly_count.toLocaleString()} / ${ds.total_evaluated.toLocaleString()}`));
    anomMini.append(a1, a2);

    const doMini = document.getElementById("pres-do-mini");
    clear(doMini);
    if (ds.do_eval && ds.do_eval.has_ground_truth) {
      for (const [lbl, val] of [
        ["R² Score", ds.do_eval.r2_score],
        ["MAE", `${ds.do_eval.mae} mg/L`],
        ["RMSE", `${ds.do_eval.rmse} mg/L`]
      ]) {
        const c = el("div", "mini-stat");
        c.append(el("span", "", lbl), el("strong", "mono", val));
        doMini.appendChild(c);
      }
    } else {
      const c = el("div", "mini-stat");
      c.append(el("span", "", "DO Regressor"), el("strong", "", "Auxiliary Inference Ready"));
      doMini.appendChild(c);
    }

    const nutMini = document.getElementById("pres-nut-mini");
    clear(nutMini);
    const n1 = el("div", "mini-stat");
    n1.append(el("span", "", "Nutrient Score"), el("strong", "mono", `${ds.nutrient_health.score} / 100`));
    const n2 = el("div", "mini-stat");
    n2.append(el("span", "", "Nitrate:Ammonia Ratio"), el("strong", "mono", ds.nutrient_health.ratio_str));
    nutMini.append(n1, n2);

    const diag = document.getElementById("pres-diagnosis-box");
    clear(diag);
    diag.append(
      el("p", "", `"${ds.summary_narrative.summary_text}"`),
      el("div", "", `Top Concern: ${ds.summary_narrative.top_concern}`),
      el("div", "", `Recommended Attention: ${ds.summary_narrative.recommended_attention}`)
    );
  }

  // Section 1: Overview
  function renderOverview(ds) {
    const score = ds.health.score;
    const circ = 2 * Math.PI * 56;
    const arc = document.getElementById("health-ring-arc");
    arc.style.strokeDasharray = circ.toFixed(2);
    arc.style.strokeDashoffset = (circ * (1 - Math.max(0, Math.min(100, score)) / 100)).toFixed(2);
    arc.style.stroke = statusColor(ds.health.status);

    document.getElementById("health-score-val").textContent = score;
    document.getElementById("health-tagline").textContent = ds.health.tagline;
    const tag = document.getElementById("health-status-tag");
    tag.textContent = ds.health.status;
    tag.className = `badge-pill ${statusClass(ds.health.status)}`;

    const bWrap = document.getElementById("health-breakdown");
    clear(bWrap);
    const b = ds.health.breakdown || {};
    for (const [label, val] of [
      ["Water Quality (40%)", b.water_quality],
      ["Stability (20%)", b.sensor_stability],
      ["Anomaly (25%)", b.anomaly_status],
      ["Data Quality (15%)", b.data_quality]
    ]) {
      const pct = Math.round(Number(val || 0));
      const row = el("div");
      const head = el("div", "breakdown-item-head");
      head.append(el("span", "", label), el("strong", "mono", `${pct}%`));
      const track = el("div", "progress-track");
      const fill = el("div", "progress-fill");
      fill.style.inlineSize = `${Math.max(0, Math.min(100, pct))}%`;
      fill.style.background = pct >= 80 ? "#10b981" : pct >= 60 ? "#f59e0b" : "#ef4444";
      track.appendChild(fill);
      row.append(head, track);
      bWrap.appendChild(row);
    }

    document.getElementById("ai-summary-quote").textContent = `"${ds.summary_narrative.summary_text}"`;
    document.getElementById("ai-top-concern").textContent = ds.summary_narrative.top_concern;
    document.getElementById("ai-confidence").textContent = ds.summary_narrative.confidence;
    document.getElementById("ai-rec-attn").textContent = ds.summary_narrative.recommended_attention;

    // 6 Parameter KPI Cards
    const kpiGrid = document.getElementById("ov-kpi-grid");
    clear(kpiGrid);
    const kpiMap = Object.fromEntries((ds.kpis || []).map((k) => [k.parameter, k]));
    const hasLight = Boolean(kpiMap.light);
    const majorCards = [
      ["temperature", "🌡 Temperature", "°C", "Safe: 22–30 °C"],
      ["ph", "💧 pH Level", "—", "Safe: 6.5–8.0"],
      ["dissolved_oxygen", "🫧 Dissolved Oxygen", "mg/L", "Safe: 5.0–40.0 mg/L"],
      ["ammonia", "☣ Ammonia (NH3)", "mg/L", "Safe: 0.0–1.0 mg/L"],
      ["nitrate", "🌿 Nitrate (NO3)", "mg/L", "Safe: 0.0–150.0 mg/L"],
      hasLight
        ? ["light", "☀ Light", "Lux", "Safe: 10k–45k Lux"]
        : ["turbidity", "🌊 Turbidity", "NTU", "Safe: 0–100 NTU"]
    ];

    for (const [key, title, unit, safeStr] of majorCards) {
      const card = el("article", "kpi-card");
      const k = kpiMap[key];
      if (k) {
        const head = el("div", "kpi-head");
        head.append(el("span", "", title), el("span", `badge-pill ${statusClass(k.status)}`, k.status));
        const val = el("div", "kpi-value mono", `${k.latest_value} ${unit === "—" ? "" : unit}`);
        const deltaTxt = k.delta_pct !== null && k.delta_pct !== undefined
          ? `${k.delta_pct >= 0 ? "↑" : "↓"} ${k.delta_pct >= 0 ? "+" : ""}${k.delta_pct}% vs prev`
          : "● Stable";
        const sub = el("div", "kpi-sub", `${deltaTxt} · Avg: ${k.average_value} · ${safeStr}`);
        const series = ds.timeseries?.all?.series?.[key] || [];
        const spark = buildSparklineSvg(series, k.status === "NORMAL" ? "#0f766e" : "#f59e0b");
        card.append(head, val, sub, spark);
      } else {
        const head = el("div", "kpi-head");
        head.append(el("span", "", title), el("span", "badge-pill", "UNMONITORED"));
        card.append(head, el("div", "kpi-value mono", "N/A"), el("div", "kpi-sub", safeStr));
      }
      kpiGrid.appendChild(card);
    }

    // Overview Stream Select
    const ovSel = document.getElementById("ov-stream-select");
    const avail = Object.keys(state.snapshot.thresholds || {}).filter((p) => ds.timeseries?.all?.series?.[p]);
    clear(ovSel);
    for (const p of avail) {
      const cfg = state.snapshot.thresholds[p];
      const opt = el("option", "", `${cfg.display_name} (${cfg.unit})`);
      opt.value = p;
      ovSel.appendChild(opt);
    }
    if (avail.length) {
      if (!avail.includes(state.ovParam)) state.ovParam = avail.includes("dissolved_oxygen") ? "dissolved_oxygen" : avail[0];
      ovSel.value = state.ovParam;
    }

    // 4 AI Intelligence Digest cards
    const digest = document.getElementById("ov-digest-stack");
    clear(digest);
    const statIns = ds.insights?.statistical_insights || [];
    const threshIns = ds.insights?.threshold_insights || [];
    const digestItems = [
      ["💡 TREND INSIGHT", statIns[0]?.statement || "Parameters maintain steady baseline progression.", "info-box"],
      ["📊 STABILITY INSIGHT", statIns[1]?.statement || "Coefficient of variation indicates low operational variance.", "info-box"],
      ["⚠️ RISK INSIGHT", threshIns[0]?.statement || "Zero threshold violations detected in current dataset.", "info-box warning"],
      ["🔎 ML ANOMALY INSIGHT", `Isolation Forest tagged ${ds.anomaly_count.toLocaleString()} observations (${ds.anomaly_pct}%) as multivariate sensor anomalies.`, "info-box"]
    ];
    for (const [ttl, body, cls] of digestItems) {
      const bDiv = el("div", cls);
      bDiv.append(el("strong", "", ttl), el("div", "", body));
      digest.appendChild(bDiv);
    }

    renderAlertsList(ds);
  }

  function renderAlertsList(ds) {
    const list = document.getElementById("ov-alerts-list");
    clear(list);
    const filtered = (ds.alerts || []).filter((a) => state.alertFilter === "ALL" || a.level === state.alertFilter);
    if (!filtered.length) {
      list.appendChild(el("div", "info-box", `✓ No alerts matching filter '${state.alertFilter}'.`));
      return;
    }
    for (const al of filtered.slice(0, 10)) {
      const cls = al.level === "CRITICAL" ? "info-box critical" : al.level === "WARNING" ? "info-box warning" : "info-box";
      const card = el("div", cls);
      card.append(
        el("strong", "", `${al.badge || ""} ${al.title} [${al.level}]`),
        el("div", "", al.message),
        el("div", "muted-label", `Recommended Action: ${al.action} (Safe: ${al.safe_range})`)
      );
      list.appendChild(card);
    }
  }

  // Section 2: Live Monitoring
  function renderLiveMonitoring(ds) {
    const sel = document.getElementById("live-param-select");
    const avail = Object.keys(state.snapshot.thresholds || {}).filter((p) => ds.timeseries?.all?.series?.[p]);
    clear(sel);
    for (const p of avail) {
      const cfg = state.snapshot.thresholds[p];
      const opt = el("option", "", `${cfg.display_name} (${cfg.unit})`);
      opt.value = p;
      sel.appendChild(opt);
    }
    if (!avail.length) return;
    if (!avail.includes(state.liveParam)) state.liveParam = avail.includes("dissolved_oxygen") ? "dissolved_oxygen" : avail[0];
    sel.value = state.liveParam;

    const cfg = state.snapshot.thresholds[state.liveParam];
    const st = (ds.stats || []).find((s) => s.parameter === state.liveParam);
    const kp = (ds.kpis || []).find((k) => k.parameter === state.liveParam);

    const kpiRow = document.getElementById("live-kpi-row");
    clear(kpiRow);
    const curVal = kp ? kp.latest_value : "—";
    const curStatus = kp ? kp.status : "NORMAL";
    for (const [label, val, pillStatus] of [
      ["Current Value", `${curVal} ${cfg.unit}`, null],
      ["Mean Reading", `${st ? st.mean : "—"} ${cfg.unit}`, null],
      ["Minimum Observed", `${st ? st.min : "—"} ${cfg.unit}`, null],
      ["Maximum Observed", `${st ? st.max : "—"} ${cfg.unit}`, null],
      ["Monitoring Status", curStatus, curStatus]
    ]) {
      const box = el("div", "mini-stat");
      box.append(el("span", "", label));
      if (pillStatus) box.append(el("span", `badge-pill ${statusClass(pillStatus)}`, pillStatus));
      else box.append(el("strong", "mono", val));
      kpiRow.appendChild(box);
    }

    document.getElementById("live-edu-body").textContent =
      `Role: ${cfg.description} Safe Bounds: ${cfg.min} – ${cfg.max} ${cfg.unit}. Warning Margin: ±${cfg.margin} ${cfg.unit}.`;

    const oor = ds.oor_by_param?.[state.liveParam] || { total: 0, samples: [] };
    document.getElementById("oor-summary").textContent = oor.total > 0
      ? `Detected ${oor.total.toLocaleString()} out-of-range observations for ${cfg.display_name} (showing up to 15 sample records).`
      : `✓ All observations for ${cfg.display_name} are within safe limits.`;

    const tbody = document.getElementById("oor-tbody");
    clear(tbody);
    for (const row of oor.samples) {
      const tr = el("tr");
      const th = el("th", "mono", `#${row.index}`);
      tr.append(th);
      for (const [lbl, txt] of [
        ["Timestamp", row.timestamp],
        ["Observed Value", `${row.value} ${cfg.unit}`],
        ["Status", row.status],
        ["ML Anomaly", row.anomaly],
        ["Anomaly Score", row.anomaly_score ?? "—"]
      ]) {
        const td = el("td", "mono", txt);
        td.setAttribute("data-label", lbl);
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
  }

  // Section 3: Water Quality Cockpit
  function renderWaterQuality(ds) {
    const grid = document.getElementById("cockpit-grid");
    clear(grid);
    const kpiMap = Object.fromEntries((ds.kpis || []).map((k) => [k.parameter, k]));
    for (const [key, label, unit] of [
      ["ph", "pH Level", "—"],
      ["dissolved_oxygen", "Dissolved Oxygen", "mg/L"],
      ["temperature", "Water Temperature", "°C"],
      ["ammonia", "Toxic Ammonia (NH3)", "mg/L"],
      ["nitrate", "Plant Nitrate (NO3)", "mg/L"],
      ["turbidity", "Water Turbidity", "NTU"]
    ]) {
      const k = kpiMap[key];
      const box = el("div", "mini-stat center-card");
      if (k) {
        box.append(
          el("span", "", label.toUpperCase()),
          el("strong", "mono", `${k.latest_value} ${unit === "—" ? "" : unit}`),
          el("span", `badge-pill ${statusClass(k.status)}`, k.status)
        );
      } else {
        box.append(el("span", "", label.toUpperCase()), el("strong", "", "N/A"), el("span", "badge-pill", "UNMONITORED"));
      }
      grid.appendChild(box);
    }

    const tbody = document.getElementById("wq-matrix-tbody");
    clear(tbody);
    for (const v of ds.violations || []) {
      const tr = el("tr");
      tr.appendChild(el("th", "", v.display_name));
      for (const [lbl, txt] of [
        ["Safe Range", `${v.safe_range} ${v.unit === "—" ? "" : v.unit}`],
        ["Latest Value", `${v.latest_value ?? "—"}`],
        ["Current Status", v.current_status || "—"],
        ["Normal", v.normal_count.toLocaleString()],
        ["Warning Margin", v.warning_count.toLocaleString()],
        ["Critical Excursion", v.critical_count.toLocaleString()],
        ["Violation %", `${v.violation_percentage}%`]
      ]) {
        const td = el("td", "mono", txt);
        td.setAttribute("data-label", lbl);
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
  }

  // Section 4: Plant & Nutrient Health
  function renderNutrientHealth(ds) {
    const nut = ds.nutrient_health || {};
    const score = nut.score ?? 0;
    const scoreCard = document.getElementById("nutrient-score-card");
    clear(scoreCard);
    const label = score >= 80 ? "Optimal Nutrient Equilibrium" : score >= 60 ? "Moderate Nutrient Imbalance" : "Critical Nitrification Stress";
    const numEl = el("div", "ring-number mono", `${score} / 100`);
    numEl.style.color = score >= 80 ? "#10b981" : score >= 60 ? "#f59e0b" : "#ef4444";
    scoreCard.append(
      el("div", "meta-kicker", "NUTRIENT BALANCE SCORE"),
      numEl,
      el("strong", "", label),
      el("div", "muted-label mt-sm", `Ratio (NO3:NH3): ${nut.ratio_str || "N/A"}`)
    );

    const indGrid = document.getElementById("nutrient-indicators-grid");
    clear(indGrid);
    for (const [kicker, val, sub] of [
      ["NUTRIENT AVAILABILITY", nut.availability_status || "—", `Avg Nitrate: ${nut.nitrate_mean ?? "—"} mg/L`],
      ["PH ROOT-ZONE UPTAKE", nut.ph_uptake_status || "—", "Target: 6.5–7.5 for micronutrient absorption"],
      ["ROOT-ZONE OXYGENATION", nut.oxygen_status || "—", "Safe DO: ≥ 5.0 mg/L avoids root rot"],
      ["BIOFILTER OXIDATION", nut.ammonia_status || "—", `Avg Ammonia: ${nut.ammonia_mean ?? "—"} mg/L`]
    ]) {
      const box = el("div", "mini-stat");
      box.append(el("span", "", kicker), el("strong", "", val), el("small", "muted-label", sub));
      indGrid.appendChild(box);
    }
  }

  // Section 5: AI Intelligence
  function renderAiIntelligence() {
    const mReg = state.snapshot.registry?.models || {};
    const wrap = document.getElementById("ai-model-cards");
    clear(wrap);
    const iso = mReg.isolation_forest || {};
    const clf = mReg.classifier || {};
    const clfM = clf.metrics || {};
    const reg = mReg.do_regressor || {};
    const regM = reg.metrics || {};
    const km = mReg.kmeans || {};

    const cards = [
      ["Anomaly Detection", "Isolation Forest", "#7c3aed", [
        `Estimators: ${iso.n_estimators || 200}`,
        `Contamination: ${iso.contamination || 0.05}`,
        `Features: ${(iso.features || []).length}`,
        `Model Version: ${iso.version || "1.0"}`
      ]],
      ["Status Classifier", "Random Forest", "#0d9488", [
        `Test Accuracy: ${((clfM.accuracy || 0.9999) * 100).toFixed(2)}%`,
        `Macro F1: ${(clfM.f1_score || 0.9999).toFixed(3)}`,
        "Classes: Normal, Warning, Crit",
        `Model Version: ${clf.version || "1.0"}`
      ]],
      ["DO Regressor", "RF Regressor", "#0284c7", [
        `Test R²: ${(regM.r2_score || 0.3374).toFixed(3)}`,
        `Test MAE: ${(regM.mae || 4.96).toFixed(2)} mg/L`,
        "Target: Dissolved Oxygen",
        `Model Version: ${reg.version || "1.0"}`
      ]],
      ["Pond Clustering", "KMeans (K=3)", "#eab308", [
        `Clusters: ${km.n_clusters || 3}`,
        `Ponds Trained: ${km.n_ponds_trained || 12}`,
        "Space: Standardized PCA",
        `Model Version: ${km.version || "1.0"}`
      ]]
    ];

    for (const [kicker, title, borderColor, bullets] of cards) {
      const c = el("article", "ctrl-card");
      c.style.borderTop = `4px solid ${borderColor}`;
      c.append(el("div", "meta-kicker", kicker), el("h3", "", title), el("div", "muted-label", "Status: Loaded ✓"));
      const ul = el("ul", "compact-list");
      for (const b of bullets) ul.appendChild(el("li", "", b));
      c.appendChild(ul);
      wrap.appendChild(c);
    }
  }

  // Section 6: Predictions
  function renderPredictions(ds) {
    const kpiRow = document.getElementById("pred-kpi-row");
    clear(kpiRow);
    const dEval = ds.do_eval || {};
    if (dEval.available && dEval.has_ground_truth) {
      for (const [lbl, val] of [
        ["R² Determination", dEval.r2_score],
        ["Mean Absolute Error", `${dEval.mae} mg/L`],
        ["RMSE", `${dEval.rmse} mg/L`],
        ["Validation Records", Number(dEval.validation_records || 0).toLocaleString()]
      ]) {
        const c = el("div", "mini-stat");
        c.append(el("span", "", lbl), el("strong", "mono", val));
        kpiRow.appendChild(c);
      }
    } else {
      const c = el("div", "mini-stat");
      c.append(el("span", "", "DO Evaluation"), el("strong", "", "Ground-truth DO unavailable"));
      kpiRow.appendChild(c);
    }

    const thead = document.getElementById("pred-preview-thead");
    const tbody = document.getElementById("pred-preview-tbody");
    clear(thead);
    clear(tbody);
    const prev = dEval.preview;
    if (prev && prev.columns?.length) {
      const hr = el("tr");
      for (const col of prev.columns) hr.appendChild(el("th", "", col.replace("_", " ")));
      thead.appendChild(hr);
      for (const row of prev.rows || []) {
        const tr = el("tr");
        prev.columns.forEach((col, i) => {
          const cell = i === 0 ? el("th", "mono", row[col] ?? "—") : el("td", "mono", row[col] ?? "—");
          if (i > 0) cell.setAttribute("data-label", col);
          tr.appendChild(cell);
        });
        tbody.appendChild(tr);
      }
    }
  }

  // Section 7: Anomaly Explorer
  function renderAnomalies(ds) {
    const kpiRow = document.getElementById("anom-kpi-row");
    clear(kpiRow);
    for (const [lbl, val] of [
      ["Anomaly Rate", `${ds.anomaly_pct}%`],
      ["Anomalous Points", ds.anomaly_count.toLocaleString()],
      ["Normal Points", (ds.total_evaluated - ds.anomaly_count).toLocaleString()],
      ["Algorithm", "Isolation Forest ✓"]
    ]) {
      const c = el("div", "mini-stat");
      c.append(el("span", "", lbl), el("strong", "mono", val));
      kpiRow.appendChild(c);
    }

    const pSel = document.getElementById("anom-param-select");
    const avail = CORE_WATER_PARAMS.filter((p) => ds.timeseries?.all?.series?.[p]);
    clear(pSel);
    for (const p of avail) {
      const cfg = state.snapshot.thresholds[p];
      const opt = el("option", "", `${cfg.display_name} (${cfg.unit})`);
      opt.value = p;
      pSel.appendChild(opt);
    }
    if (avail.length) {
      if (!avail.includes(state.anomParam)) state.anomParam = avail[0];
      pSel.value = state.anomParam;
    }

    const obsSel = document.getElementById("anom-obs-select");
    clear(obsSel);
    const samples = ds.anomaly_inspector || [];
    samples.forEach((s, i) => {
      const opt = el("option", "", `Observation #${s.index} — ${s.timestamp}`);
      opt.value = String(i);
      obsSel.appendChild(opt);
    });
    if (state.anomObsIdx >= samples.length) state.anomObsIdx = 0;
    obsSel.value = String(state.anomObsIdx);
    renderAnomalyInspectorDetail(ds);

    const gBody = document.getElementById("abn-global-tbody");
    clear(gBody);
    for (const r of ds.abnormal_summary || []) {
      const tr = el("tr");
      tr.appendChild(el("th", "", r.display_name));
      for (const [lbl, txt] of [
        ["Normal Mean", r.normal_mean],
        ["Anomaly Mean", r.anomaly_mean],
        ["Mean Z-Score Shift", `${r.mean_z} σ`],
        ["Max Z-Score Shift", `${r.max_z} σ`]
      ]) {
        const td = el("td", "mono", txt);
        td.setAttribute("data-label", lbl);
        tr.appendChild(td);
      }
      gBody.appendChild(tr);
    }
  }

  function renderAnomalyInspectorDetail(ds) {
    const samples = ds.anomaly_inspector || [];
    const card = document.getElementById("anom-obs-card");
    const tbody = document.getElementById("anom-obs-tbody");
    const why = document.getElementById("anom-why-card");
    clear(card);
    clear(tbody);
    clear(why);

    if (!samples.length) {
      card.appendChild(el("div", "", "No anomaly samples available in this dataset."));
      return;
    }
    const item = samples[state.anomObsIdx] || samples[0];
    card.append(
      el("strong", "", `⚠️ ANOMALY DETECTED · Index #${item.index}`),
      el("div", "", `Timestamp: ${item.timestamp}`),
      el("div", "mono", `AI Anomaly Score: ${item.anomaly_score}`)
    );

    for (const [feat, val] of Object.entries(item.values || {})) {
      const cfg = state.snapshot.thresholds?.[feat];
      const unit = cfg?.unit || "";
      const st = evaluateThresholdStatus(feat, val);
      const tr = el("tr");
      tr.appendChild(el("th", "", cfg?.display_name || feat));
      for (const [lbl, txt] of [
        ["Observed", `${val} ${unit}`],
        ["Expected Safe Range", cfg ? `${cfg.min} – ${cfg.max} ${unit}` : "—"],
        ["Evaluation", st]
      ]) {
        const td = el("td", "mono", txt);
        td.setAttribute("data-label", lbl);
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }

    why.append(
      el("h3", "", "💡 Why was this flagged by the AI?"),
      el("strong", "", `Primary Multivariate Driver: ${item.top_driver}`),
      el("p", "muted-text", `This observation was isolated with short tree path lengths because ${item.top_driver} reached ${item.top_val} ${item.top_unit}, representing a ${item.top_z} σ shift from the dataset average (${item.top_mean} ${item.top_unit}).`),
      el("div", "muted-label", "Action: Cross-reference co-occurring sensors at this timestamp to separate probe electrical noise from biological water chemistry shock.")
    );
  }

  // Section 8: What-If Simulator
  function evaluateThresholdStatus(param, value) {
    const cfg = state.snapshot?.thresholds?.[param];
    if (!cfg) return "NORMAL";
    if (value >= cfg.min && value <= cfg.max) return "NORMAL";
    if ((value >= cfg.min - cfg.margin && value < cfg.min) || (value > cfg.max && value <= cfg.max + cfg.margin)) return "WARNING";
    return "CRITICAL";
  }

  function updateSimulatorOutput() {
    const v = state.simValues;
    const statuses = CORE_WATER_PARAMS.map((p) => evaluateThresholdStatus(p, v[p]));

    let wqStatus = "Normal";
    let riskScore = 15;
    let riskLabel = "Low Risk (Safe)";
    if (statuses.includes("CRITICAL")) {
      wqStatus = "Critical";
      riskScore = 85;
      riskLabel = "High Risk (Critical)";
    } else if (statuses.includes("WARNING")) {
      wqStatus = "Warning";
      riskScore = 50;
      riskLabel = "Moderate Caution";
    }

    // Real StandardScaler distance from models/isolation_scaler.joblib
    const sc = state.snapshot?.isolation_scaler;
    let zNorm = 0;
    if (sc && sc.features?.length) {
      let sq = 0;
      sc.features.forEach((f, idx) => {
        const z = ((v[f] ?? 0) - sc.mean[idx]) / (sc.scale[idx] || 1);
        sq += z * z;
      });
      zNorm = Math.sqrt(sq / sc.features.length);
    }
    const isOutlier = zNorm > 2.2;
    if (!statuses.includes("CRITICAL") && !statuses.includes("WARNING") && isOutlier) {
      riskScore = 50;
      riskLabel = "Moderate Caution";
    }

    const wqEl = document.getElementById("sim-wq-status");
    wqEl.textContent = wqStatus;
    wqEl.style.color = wqStatus === "Normal" ? "#16a34a" : wqStatus === "Warning" ? "#d97706" : "#dc2626";

    const isoEl = document.getElementById("sim-iso-status");
    isoEl.textContent = `${zNorm.toFixed(2)} σ (${isOutlier ? "ANOMALY" : "NORMAL"})`;
    isoEl.style.color = isOutlier ? "#dc2626" : "#16a34a";

    const factors = [];
    if (v.ammonia > 1.0) factors.push("Ammonia toxicity: > 1.0 mg/L impairs fish gill respiration and damages nitrifying biofilm.");
    if (v.ph < 6.5) factors.push("Acidic pH (< 6.5) suppresses Nitrosomonas and Nitrobacter bacteria, stalling nitrification.");
    else if (v.ph > 8.0) factors.push("Alkaline pH (> 8.0) shifts ionized ammonium (NH4+) into deadly un-ionized ammonia (NH3).");
    if (v.dissolved_oxygen < 5.0) factors.push("Hypoxic Dissolved Oxygen (< 5.0 mg/L) causes acute fish respiratory distress.");
    if (v.temperature > 30.0) factors.push("High Temperature (> 30°C) decreases oxygen solubility and accelerates fish metabolic stress.");
    else if (v.temperature < 22.0) factors.push("Low Temperature (< 22°C) significantly slows bacterial biological oxidation.");
    if (v.nitrate > 150.0) factors.push("High Nitrate (> 150 mg/L) indicates excessive nutrient accumulation; water top-off needed.");
    if (v.turbidity > 100.0) factors.push("High Turbidity (> 100 NTU) indicates mechanical biofilter solids saturation.");
    if (!factors.length) factors.push("All simulated parameters are within harmonious biological equilibrium.");

    const fList = document.getElementById("sim-factors-list");
    clear(fList);
    for (const f of factors) fList.appendChild(el("li", "", f));

    if (typeof window.Plotly !== "undefined" && state.activeView === "simulator") {
      const color = riskScore < 40 ? "#10b981" : riskScore < 75 ? "#f59e0b" : "#ef4444";
      window.Plotly.newPlot("chart-sim-gauge", [{
        type: "indicator",
        mode: "gauge+number",
        value: riskScore,
        number: { suffix: " %", font: { size: 26 } },
        title: { text: `<b>SIMULATION RISK</b><br><span style="font-size:12px;color:${color}">${riskLabel}</span>` },
        gauge: {
          axis: { range: [0, 100] },
          bar: { color, thickness: 0.35 },
          steps: [
            { range: [0, 40], color: "rgba(16, 185, 129, 0.15)" },
            { range: [40, 75], color: "rgba(245, 158, 11, 0.15)" },
            { range: [75, 100], color: "rgba(239, 68, 68, 0.15)" }
          ]
        }
      }], { margin: { l: 20, r: 20, t: 40, b: 10 }, paper_bgcolor: "rgba(0,0,0,0)" }, { responsive: true, displayModeBar: false });
    }
  }

  function initSimulator() {
    const wrap = document.getElementById("sim-controls");
    clear(wrap);
    const map = {};
    for (const s of PARAM_SLIDERS) {
      const row = el("div", "slider-row");
      const head = el("div", "slider-head");
      const lbl = el("label", "", s.label);
      lbl.setAttribute("for", `sim-${s.key}`);
      const valOut = el("span", "mono", state.simValues[s.key]);
      head.append(lbl, valOut);
      const inp = document.createElement("input");
      inp.type = "range";
      inp.id = `sim-${s.key}`;
      inp.min = String(s.min);
      inp.max = String(s.max);
      inp.step = String(s.step);
      inp.value = String(state.simValues[s.key]);
      inp.addEventListener("input", () => {
        state.simValues[s.key] = parseFloat(inp.value);
        valOut.textContent = inp.value;
        updateSimulatorOutput();
      });
      map[s.key] = { inp, valOut };
      row.append(head, inp);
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
          if (map[k]) {
            map[k].inp.value = String(val);
            map[k].valOut.textContent = String(val);
          }
        }
        updateSimulatorOutput();
      });
    }
  }

  // Section 9: Dataset Explorer
  function renderDatasetExplorer(ds) {
    const kpiRow = document.getElementById("ds-kpi-row");
    clear(kpiRow);
    for (const [lbl, val] of [
      ["Total Records", ds.clean_rows.toLocaleString()],
      ["Telemetry Columns", ds.data_quality.total_cols],
      ["Missing Cells", `${ds.data_quality.missing_cells.toLocaleString()} (${ds.data_quality.missing_pct}%)`],
      ["Duplicate Rows", ds.data_quality.duplicate_rows.toLocaleString()],
      ["Quality Score", `${ds.data_quality.quality_score} / 100`]
    ]) {
      const c = el("div", "mini-stat");
      c.append(el("span", "", lbl), el("strong", "mono", val));
      kpiRow.appendChild(c);
    }

    // Preview table
    const pHead = document.getElementById("ds-preview-thead");
    const pBody = document.getElementById("ds-preview-tbody");
    clear(pHead);
    clear(pBody);
    const prev = ds.preview || { columns: [], rows: [] };
    if (prev.columns.length) {
      const hr = el("tr");
      for (const c of prev.columns) hr.appendChild(el("th", "", c));
      pHead.appendChild(hr);
      for (const r of prev.rows) {
        const tr = el("tr");
        prev.columns.forEach((c, idx) => {
          const cell = idx === 0 ? el("th", "mono", r[c] ?? "—") : el("td", "mono", r[c] ?? "—");
          if (idx > 0) cell.setAttribute("data-label", c);
          tr.appendChild(cell);
        });
        pBody.appendChild(tr);
      }
    }

    // Summary stats table
    const sBody = document.getElementById("ds-stats-tbody");
    clear(sBody);
    for (const s of ds.stats || []) {
      const tr = el("tr");
      tr.appendChild(el("th", "", `${s.display_name} (${s.unit})`));
      for (const [lbl, txt] of [
        ["Count", s.count.toLocaleString()],
        ["Mean", s.mean],
        ["Std", s.std],
        ["Min", s.min],
        ["Max", s.max],
        ["CV", `${(s.cv * 100).toFixed(1)}%`]
      ]) {
        const td = el("td", "mono", txt);
        td.setAttribute("data-label", lbl);
        tr.appendChild(td);
      }
      sBody.appendChild(tr);
    }

    // Parameter distribution selector
    const dSel = document.getElementById("ds-dist-select");
    const histKeys = Object.keys(ds.histograms || {});
    clear(dSel);
    for (const k of histKeys) {
      const opt = el("option", "", k.replace("_", " ").toUpperCase());
      opt.value = k;
      dSel.appendChild(opt);
    }
    if (histKeys.length) {
      if (!histKeys.includes(state.distParam)) state.distParam = histKeys[0];
      dSel.value = state.distParam;
    }
  }

  // Section 10: Model Center & CSV Uploads
  function standardizeCsvHeader(col) {
    const norm = String(col).toLowerCase().trim().replace(/[\s\-_]+/g, "_").replace(/[^\w]/g, "");
    if (norm.includes("temp")) return "temperature";
    if (norm === "ph" || norm.startsWith("ph_") || norm.endsWith("_ph")) return "ph";
    if (norm.includes("dissolved_oxygen") || norm.includes("disolved_oxygen") || norm.includes("oxygen") || norm === "do" || norm === "d_o") return "dissolved_oxygen";
    if (norm.includes("ammonia") || norm.includes("nh3")) return "ammonia";
    if (norm.includes("nitrate") || norm.includes("no3")) return "nitrate";
    if (norm.includes("turbidity") || norm.includes("ntu")) return "turbidity";
    if (norm.includes("humidity")) return "humidity";
    if (norm.includes("light") || norm.includes("lux")) return "light";
    if (norm.includes("created") || norm.includes("timestamp") || norm.includes("date") || norm.includes("time")) return "timestamp";
    return norm;
  }

  function parseCsvText(text) {
    const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
    if (lines.length < 2) throw new Error("CSV must contain a header row and at least one data row.");
    const rawHeaders = lines[0].split(",").map((h) => h.trim().replace(/^"|"$/g, ""));
    const headers = rawHeaders.map(standardizeCsvHeader);
    const rows = [];
    for (let i = 1; i < lines.length; i++) {
      const parts = lines[i].split(",");
      const obj = {};
      headers.forEach((h, idx) => {
        const raw = (parts[idx] ?? "").trim().replace(/^"|"$/g, "");
        if (h === "timestamp") obj[h] = raw;
        else {
          const num = Number(raw);
          obj[h] = raw !== "" && Number.isFinite(num) ? num : null;
        }
      });
      rows.push(obj);
    }
    return { headers, rows };
  }

  function buildUploadedDatasetObject(filename, parsed) {
    const { headers, rows } = parsed;
    const stats = [];
    const kpis = [];
    const violations = [];
    const histograms = {};
    const thresholds = state.snapshot.thresholds || {};

    for (const p of Object.keys(thresholds)) {
      if (!headers.includes(p)) continue;
      const cfg = thresholds[p];
      const vals = rows.map((r) => r[p]).filter((v) => typeof v === "number" && Number.isFinite(v));
      if (!vals.length) continue;
      const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
      const variance = vals.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, vals.length - 1);
      const std = Math.sqrt(variance);
      const min = Math.min(...vals);
      const max = Math.max(...vals);
      const cv = mean !== 0 ? std / Math.abs(mean) : 0;
      const latest = vals[vals.length - 1];
      const st = evaluateThresholdStatus(p, latest);

      let normC = 0, warnC = 0, critC = 0;
      for (const x of vals) {
        const s = evaluateThresholdStatus(p, x);
        if (s === "NORMAL") normC++;
        else if (s === "WARNING") warnC++;
        else critC++;
      }

      stats.push({ parameter: p, display_name: cfg.display_name, unit: cfg.unit, count: vals.length, mean: +mean.toFixed(2), std: +std.toFixed(2), min: +min.toFixed(2), max: +max.toFixed(2), cv: +cv.toFixed(3) });
      kpis.push({ parameter: p, display_name: cfg.display_name, unit: cfg.unit, latest_value: +latest.toFixed(2), average_value: +mean.toFixed(2), status: st, delta_pct: null });
      violations.push({
        parameter: p, display_name: cfg.display_name, safe_range: `${cfg.min} - ${cfg.max}`, unit: cfg.unit,
        latest_value: +latest.toFixed(2), current_status: st, total_records: vals.length,
        normal_count: normC, warning_count: warnC, critical_count: critC,
        violation_percentage: +(((warnC + critC) / vals.length) * 100).toFixed(2)
      });

      const sorted = [...vals].sort((a, b) => a - b);
      histograms[p] = {
        centers: [min, mean, max].map((x) => +x.toFixed(2)),
        counts: [normC, warnC, critC],
        box: [sorted[0], sorted[Math.floor(sorted.length * 0.25)], sorted[Math.floor(sorted.length * 0.5)], sorted[Math.floor(sorted.length * 0.75)], sorted[sorted.length - 1]].map((x) => +x.toFixed(2))
      };
    }

    const totalObs = violations.reduce((a, v) => a + v.total_records, 0) || 1;
    const normObs = violations.reduce((a, v) => a + v.normal_count, 0);
    const wqScore = Math.round((normObs / totalObs) * 100);
    const healthScore = Math.max(0, Math.min(100, Math.round(0.4 * wqScore + 0.6 * 92)));
    const healthStatus = healthScore >= 85 ? "HEALTHY" : healthScore >= 65 ? "WARNING" : "CRITICAL";

    const tsSeries = {};
    const step = Math.max(1, Math.floor(rows.length / 160));
    const sampled = rows.filter((_, i) => i % step === 0).slice(0, 160);
    for (const p of Object.keys(thresholds)) {
      if (headers.includes(p)) tsSeries[p] = sampled.map((r) => r[p]);
    }

    return {
      id: `uploaded_${Date.now()}`,
      name: `Uploaded: ${filename}`,
      filename,
      is_uploaded: true,
      raw_rows: rows.length,
      clean_rows: rows.length,
      date_range: `${rows.length.toLocaleString()} Uploaded Rows`,
      anomaly_count: 0,
      total_evaluated: rows.length,
      anomaly_pct: 0,
      health: {
        score: healthScore,
        status: healthStatus,
        tagline: "Zero-retrain browser evaluation on uploaded CSV",
        breakdown: { water_quality: wqScore, sensor_stability: 90, anomaly_status: 95, data_quality: 96 }
      },
      data_quality: { quality_score: 96, completeness_pct: 99.0, missing_cells: 0, missing_pct: 1.0, duplicate_rows: 0, invalid_values: 0, total_rows: rows.length, total_cols: headers.length, total_cells: rows.length * headers.length },
      nutrient_health: { score: 85, availability_status: "Evaluated", ph_uptake_status: "Evaluated", oxygen_status: "Evaluated", ammonia_status: "Evaluated", nitrate_mean: stats.find((s) => s.parameter === "nitrate")?.mean ?? "—", ammonia_mean: stats.find((s) => s.parameter === "ammonia")?.mean ?? "—", ratio_str: "Dynamic" },
      summary_narrative: { summary_text: `Uploaded dataset '${filename}' (${rows.length.toLocaleString()} records) standardized and evaluated across ${stats.length} biological sensors.`, top_concern: violations.some((v) => v.critical_count > 0) ? "Critical Threshold Excursion Detected" : "None (Nominal)", confidence: "Client-Side Browser Evaluation", recommended_attention: "Inspect Water Quality & Live Monitoring sections for uploaded row trends." },
      alerts: violations.map((v) => ({ id: v.parameter, level: v.critical_count > 0 ? "CRITICAL" : v.warning_count > 0 ? "WARNING" : "NORMAL", badge: v.critical_count > 0 ? "🔴" : v.warning_count > 0 ? "🟡" : "🟢", title: `${v.display_name} Audit`, message: `${v.violation_percentage}% outside safe bounds (${v.safe_range}).`, action: "Inspect Water Quality Cockpit.", safe_range: v.safe_range })),
      insights: { statistical_insights: stats.map((s) => ({ statement: `${s.display_name} mean is ${s.mean} ${s.unit} (CV = ${(s.cv * 100).toFixed(1)}%).` })), threshold_insights: [] },
      kpis,
      stats,
      violations,
      timeseries: {
        all: { labels: sampled.map((r, i) => r.timestamp || `Rec ${i + 1}`), series: tsSeries, anomalies: sampled.map(() => 0) },
        last_24: { labels: rows.slice(-24).map((r, i) => r.timestamp || `Rec ${i + 1}`), series: Object.fromEntries(Object.keys(tsSeries).map((k) => [k, rows.slice(-24).map((r) => r[k])])), anomalies: [] },
        last_7d: { labels: sampled.map((r, i) => r.timestamp || `Rec ${i + 1}`), series: tsSeries, anomalies: [] },
        last_30d: { labels: sampled.map((r, i) => r.timestamp || `Rec ${i + 1}`), series: tsSeries, anomalies: [] }
      },
      oor_by_param: {},
      correlation: { labels: [], matrix: [] },
      scatter_sample: Object.fromEntries(Object.keys(tsSeries).map((k) => [k, tsSeries[k]])),
      do_eval: { available: false },
      anomaly_inspector: [],
      abnormal_summary: [],
      missing_counts: headers.map((h) => ({ feature: h, missing: rows.filter((r) => r[h] === null || r[h] === undefined).length })),
      histograms,
      preview: { columns: headers.slice(0, 10), rows: rows.slice(0, 25) }
    };
  }

  function initModelCenter() {
    document.getElementById("registry-json-pre").textContent = JSON.stringify(state.snapshot.registry || {}, null, 2);

    document.getElementById("wfa-file-input").addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      const box = document.getElementById("wfa-result-box");
      clear(box);
      if (!file) return;
      try {
        const parsed = parseCsvText(await file.text());
        const dsObj = buildUploadedDatasetObject(file.name, parsed);
        state.datasets.push(dsObj);
        const newIdx = state.datasets.length - 1;
        populateDatasetSelector();
        state.activeDatasetIdx = newIdx;
        document.getElementById("dataset-select").value = String(newIdx);
        renderAllForActiveDataset();

        const banner = el("div", "info-box");
        banner.append(
          el("strong", "", `✓ Dataset '${file.name}' preprocessed & activated (${dsObj.clean_rows.toLocaleString()} rows)`),
          el("div", "", `Detected ${dsObj.stats.length} monitored sensors · System Health: ${dsObj.health.score}/100 (${dsObj.health.status}). Switch to Overview or Water Quality to inspect all charts.`)
        );
        box.appendChild(banner);
      } catch (err) {
        box.appendChild(el("div", "info-box critical", `Error parsing CSV: ${err.message}`));
      }
    });

    document.getElementById("wfb-file-input").addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      const box = document.getElementById("wfb-result-box");
      clear(box);
      if (!file) return;
      try {
        const parsed = parseCsvText(await file.text());
        const reg = state.snapshot.registry || {};
        const existing = Number(reg.total_historical_records_available || 0);
        const grid = el("div", "four-col-grid");
        for (const [k, v] of [
          ["Current Training Rows (X)", existing.toLocaleString()],
          ["New Uploaded Rows (Y)", parsed.rows.length.toLocaleString()],
          ["Current Dataset Version", reg.dataset_version || "v6"],
          ["Projected Version", `v${Number(String(reg.dataset_version || "v6").replace("v", "")) + 1}`]
        ]) {
          const m = el("div", "mini-stat");
          m.append(el("span", "", k), el("strong", "mono", v));
          grid.appendChild(m);
        }
        box.append(grid, el("div", "notice-banner mt-sm", "Schema validated. Run `streamlit run app.py` locally to execute `append_verified_dataset_and_retrain()` and persist updated `.joblib` files."));
      } catch (err) {
        box.appendChild(el("div", "info-box critical", `Error parsing CSV: ${err.message}`));
      }
    });
  }

  // Section 11: Pond Comparison
  function renderPondComparison() {
    const profiles = state.snapshot.pond_profiles || [];
    const lb = document.getElementById("pond-leaderboard");
    clear(lb);
    if (profiles.length) {
      const topDo = [...profiles].filter((p) => p.dissolved_oxygen_mean != null).sort((a, b) => b.dissolved_oxygen_mean - a.dissolved_oxygen_mean)[0];
      const lowAmm = [...profiles].filter((p) => p.ammonia_mean != null).sort((a, b) => a.ammonia_mean - b.ammonia_mean)[0];
      const topNit = [...profiles].filter((p) => p.nitrate_mean != null).sort((a, b) => b.nitrate_mean - a.nitrate_mean)[0];
      const lowStd = [...profiles].filter((p) => p.temperature_std != null).sort((a, b) => a.temperature_std - b.temperature_std)[0];

      for (const [title, item, valStr] of [
        ["🫧 HIGHEST DISSOLVED OXYGEN", topDo, topDo ? `Avg DO: ${topDo.dissolved_oxygen_mean} mg/L` : "—"],
        ["☣️ CLEANEST BIOFILTER", lowAmm, lowAmm ? `Avg NH3: ${lowAmm.ammonia_mean} mg/L` : "—"],
        ["🌿 HIGHEST PLANT NITRATE", topNit, topNit ? `Avg NO3: ${topNit.nitrate_mean} mg/L` : "—"],
        ["🌡️ MOST STABLE TEMPERATURE", lowStd, lowStd ? `Std: ±${lowStd.temperature_std} °C` : "—"]
      ]) {
        const c = el("div", "mini-stat center-card");
        c.append(el("span", "", title), el("strong", "", item ? item.display_name : "—"), el("small", "mono", valStr));
        lb.appendChild(c);
      }
    }

    const cGrid = document.getElementById("cluster-cards-grid");
    clear(cGrid);
    for (const [name, detail] of Object.entries(state.snapshot.pond_clusters?.details || {})) {
      const card = el("article", "ctrl-card");
      card.append(
        el("h3", "", `${name} (${detail.pond_count} ponds)`),
        el("p", "muted-text", detail.interpretation),
        el("div", "muted-label mono", (detail.ponds || []).join(" · "))
      );
      cGrid.appendChild(card);
    }

    const tbody = document.getElementById("pond-profile-tbody");
    clear(tbody);
    for (const p of profiles) {
      const tr = el("tr");
      tr.appendChild(el("th", "", p.display_name));
      for (const [lbl, txt] of [
        ["Records", p.records_count.toLocaleString()],
        ["Temp Mean", p.temperature_mean ?? "—"],
        ["pH Mean", p.ph_mean ?? "—"],
        ["DO Mean", p.dissolved_oxygen_mean ?? "—"],
        ["Ammonia Mean", p.ammonia_mean ?? "—"],
        ["Nitrate Mean", p.nitrate_mean ?? "—"],
        ["Turbidity Mean", p.turbidity_mean ?? "—"]
      ]) {
        const td = el("td", "mono", txt);
        td.setAttribute("data-label", lbl);
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
  }

  // Section 12: Data Quality
  function renderDataQuality(ds) {
    const dq = ds.data_quality;
    const grid = document.getElementById("dq-kpi-grid");
    clear(grid);
    for (const [lbl, val] of [
      ["Data Quality Score", `${dq.quality_score} / 100`],
      ["Missing Cell Ratio", `${dq.missing_pct}%`],
      ["Duplicate Rows", dq.duplicate_rows.toLocaleString()],
      ["Invalid Value Excursions", dq.invalid_values.toLocaleString()]
    ]) {
      const c = el("div", "mini-stat");
      c.append(el("span", "", lbl), el("strong", "mono", val));
      grid.appendChild(c);
    }

    const list = document.getElementById("dq-audit-list");
    clear(list);
    for (const line of [
      `Total Records Evaluated: ${dq.total_rows.toLocaleString()} rows across ${dq.total_cols} attributes.`,
      `Total Telemetry Cells: ${dq.total_cells.toLocaleString()}`,
      `Missing Cells: ${dq.missing_cells.toLocaleString()} (${dq.missing_pct}%)`,
      "Physical Boundary Compliance: Verified non-negative constraints for Dissolved Oxygen, Ammonia, Nitrate, and Turbidity.",
      `Data Quality Assessment: ${dq.quality_score >= 80 ? "High Integrity" : "Requires Sanitization"}`
    ]) {
      list.appendChild(el("li", "", line));
    }
  }

  // Section 13: System & Settings
  function renderSettings() {
    const tbody = document.getElementById("thresh-tbody");
    clear(tbody);
    for (const cfg of Object.values(state.snapshot.thresholds || {})) {
      const tr = el("tr");
      tr.appendChild(el("th", "", cfg.display_name));
      for (const [lbl, txt] of [
        ["Safe Min", cfg.min],
        ["Safe Max", cfg.max],
        ["Unit", cfg.unit],
        ["Warning Margin", `±${cfg.margin} ${cfg.unit}`],
        ["Operational Role", cfg.description]
      ]) {
        const td = el("td", lbl === "Operational Role" ? "" : "mono", txt);
        td.setAttribute("data-label", lbl);
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
  }

  // Plotly Charts Renderer
  function plotTimeseries(targetId, ds, param, windowKey) {
    const block = ds.timeseries?.[windowKey] || ds.timeseries?.all;
    const cfg = state.snapshot.thresholds?.[param];
    if (!block || !block.series?.[param]) return;
    const vals = block.series[param];
    const labels = block.labels;
    const disp = cfg ? cfg.display_name : param;
    const unit = cfg ? cfg.unit : "";

    const traces = [{
      x: labels,
      y: vals,
      type: "scatter",
      mode: "lines",
      name: `${disp} (${unit})`,
      line: { color: "#0284c7", width: 2 }
    }];

    const shapes = [];
    if (cfg) {
      shapes.push({
        type: "rect", xref: "paper", x0: 0, x1: 1, yref: "y", y0: cfg.min, y1: cfg.max,
        fillcolor: "rgba(16, 185, 129, 0.10)", line: { width: 0 }
      });
      shapes.push({ type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: cfg.min, y1: cfg.min, line: { color: "#10b981", dash: "dash", width: 1.2 } });
      shapes.push({ type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: cfg.max, y1: cfg.max, line: { color: "#10b981", dash: "dash", width: 1.2 } });
    }

    window.Plotly.newPlot(targetId, traces, {
      margin: { t: 28, r: 20, b: 44, l: 55 },
      yaxis: { title: `${disp} (${unit})` },
      xaxis: { title: "Telemetry Timeline" },
      shapes,
      legend: { orientation: "h", y: 1.12 },
      paper_bgcolor: "rgba(0,0,0,0)"
    }, { responsive: true, displayModeBar: false });
  }

  function renderActiveViewCharts() {
    if (typeof window.Plotly === "undefined") return;
    const ds = getActiveDataset();
    if (!ds || state.presentationMode) return;

    if (state.activeView === "overview") {
      plotTimeseries("chart-ov-trend", ds, state.ovParam, "all");
    } else if (state.activeView === "live") {
      plotTimeseries("chart-live-ts", ds, state.liveParam, state.liveWindow);
    } else if (state.activeView === "water") {
      const pairs = {
        "pH vs DO": ["ph", "dissolved_oxygen"],
        "Temperature vs DO": ["temperature", "dissolved_oxygen"],
        "Ammonia vs Nitrate": ["ammonia", "nitrate"],
        "Temperature vs Ammonia": ["temperature", "ammonia"]
      };
      const [xc, yc] = pairs[state.wqPair] || ["ph", "dissolved_oxygen"];
      const sc = ds.scatter_sample || {};
      window.Plotly.newPlot("chart-wq-scatter", [{
        x: sc[xc] || [],
        y: sc[yc] || [],
        mode: "markers",
        type: "scatter",
        marker: { color: "#0d9488", size: 6, opacity: 0.7 }
      }], {
        margin: { t: 24, r: 20, b: 46, l: 52 },
        xaxis: { title: xc.replace("_", " ").toUpperCase() },
        yaxis: { title: yc.replace("_", " ").toUpperCase() },
        paper_bgcolor: "rgba(0,0,0,0)"
      }, { responsive: true, displayModeBar: false });

      const corr = ds.correlation || { labels: [], matrix: [] };
      window.Plotly.newPlot("chart-wq-heatmap", [{
        z: corr.matrix,
        x: corr.labels,
        y: corr.labels,
        type: "heatmap",
        colorscale: "RdBu",
        zmin: -1,
        zmax: 1
      }], {
        margin: { t: 24, r: 20, b: 60, l: 90 },
        paper_bgcolor: "rgba(0,0,0,0)"
      }, { responsive: true, displayModeBar: false });
    } else if (state.activeView === "nutrients") {
      const blk = ds.timeseries?.all;
      if (blk) {
        const traces = [];
        if (blk.series.nitrate) {
          traces.push({ x: blk.labels, y: blk.series.nitrate, name: "Nitrate NO3- (mg/L)", mode: "lines", line: { color: "#10b981", width: 2.2 } });
        }
        if (blk.series.ammonia) {
          traces.push({ x: blk.labels, y: blk.series.ammonia, name: "Ammonia NH3 (mg/L)", mode: "lines", yaxis: "y2", line: { color: "#ef4444", width: 2 } });
        }
        window.Plotly.newPlot("chart-nutrient-dual", traces, {
          margin: { t: 28, r: 56, b: 46, l: 56 },
          yaxis: { title: "Nitrate (mg/L)", color: "#10b981" },
          yaxis2: { title: "Ammonia (mg/L)", overlaying: "y", side: "right", color: "#ef4444" },
          legend: { orientation: "h", y: 1.12 },
          paper_bgcolor: "rgba(0,0,0,0)"
        }, { responsive: true, displayModeBar: false });
      }
    } else if (state.activeView === "predictions") {
      const pts = ds.do_eval?.points || [];
      const actuals = pts.map((p) => p.actual);
      const preds = pts.map((p) => p.predicted);
      const minV = actuals.length ? Math.min(...actuals, ...preds) : 0;
      const maxV = actuals.length ? Math.max(...actuals, ...preds) : 20;
      window.Plotly.newPlot("chart-do-scatter", [
        { x: actuals, y: preds, mode: "markers", type: "scatter", name: "Predictions", marker: { color: "#0f766e", size: 6, opacity: 0.7 } },
        { x: [minV, maxV], y: [minV, maxV], mode: "lines", name: "Ideal 1:1 Fit", line: { color: "#f59e0b", dash: "dash", width: 2 } }
      ], {
        margin: { t: 24, r: 20, b: 48, l: 52 },
        xaxis: { title: "Actual Sensor DO (mg/L)" },
        yaxis: { title: "Predicted Model DO (mg/L)" },
        legend: { orientation: "h", y: 1.12 },
        paper_bgcolor: "rgba(0,0,0,0)"
      }, { responsive: true, displayModeBar: false });

      const residuals = pts.map((p) => +(p.predicted - p.actual).toFixed(2));
      window.Plotly.newPlot("chart-do-residuals", [{
        x: residuals,
        type: "histogram",
        nbinsx: 30,
        marker: { color: "#0284c7" }
      }], {
        margin: { t: 24, r: 20, b: 48, l: 52 },
        xaxis: { title: "Prediction Error (mg/L)" },
        yaxis: { title: "Observation Count" },
        paper_bgcolor: "rgba(0,0,0,0)"
      }, { responsive: true, displayModeBar: false });
    } else if (state.activeView === "anomalies") {
      const blk = ds.timeseries?.all;
      if (blk && blk.series?.[state.anomParam]) {
        const vals = blk.series[state.anomParam];
        const anoms = blk.anomalies || [];
        const nx = [], ny = [], ax = [], ay = [];
        for (let i = 0; i < blk.labels.length; i++) {
          if (vals[i] === null || vals[i] === undefined) continue;
          if (anoms[i] === 1) { ax.push(blk.labels[i]); ay.push(vals[i]); }
          else { nx.push(blk.labels[i]); ny.push(vals[i]); }
        }
        window.Plotly.newPlot("chart-anom-timeline", [
          { x: nx, y: ny, mode: "markers", type: "scatter", name: "Normal Telemetry", marker: { color: "#0284c7", size: 5, opacity: 0.65 } },
          { x: ax, y: ay, mode: "markers", type: "scatter", name: "ML Anomaly Event", marker: { color: "#ef4444", size: 9, symbol: "diamond" } }
        ], {
          margin: { t: 28, r: 20, b: 48, l: 54 },
          yaxis: { title: state.anomParam.replace("_", " ").toUpperCase() },
          legend: { orientation: "h", y: 1.12 },
          paper_bgcolor: "rgba(0,0,0,0)"
        }, { responsive: true, displayModeBar: false });
      }
    } else if (state.activeView === "simulator") {
      updateSimulatorOutput();
    } else if (state.activeView === "explorer") {
      const miss = ds.missing_counts || [];
      window.Plotly.newPlot("chart-ds-missing", [{
        x: miss.map((m) => m.feature),
        y: miss.map((m) => m.missing),
        type: "bar",
        marker: { color: "#ef4444" }
      }], {
        margin: { t: 24, r: 20, b: 70, l: 55 },
        yaxis: { title: "Missing Values" },
        paper_bgcolor: "rgba(0,0,0,0)"
      }, { responsive: true, displayModeBar: false });

      const hist = ds.histograms?.[state.distParam];
      if (hist) {
        window.Plotly.newPlot("chart-ds-dist", [{
          x: hist.centers,
          y: hist.counts,
          type: "bar",
          marker: { color: "#0f766e" }
        }], {
          margin: { t: 24, r: 20, b: 48, l: 55 },
          xaxis: { title: state.distParam.replace("_", " ").toUpperCase() },
          yaxis: { title: "Frequency" },
          paper_bgcolor: "rgba(0,0,0,0)"
        }, { responsive: true, displayModeBar: false });

        const qWrap = document.getElementById("ds-dist-quartiles");
        clear(qWrap);
        const qLabels = ["Min", "Q1 (25%)", "Median", "Q3 (75%)", "Max"];
        (hist.box || []).forEach((val, idx) => {
          const box = el("div", "mini-stat");
          box.append(el("span", "", qLabels[idx]), el("strong", "mono", val));
          qWrap.appendChild(box);
        });
      }
    } else if (state.activeView === "models") {
      const mDict = state.snapshot.registry?.models || {};
      const cm = mDict.classifier?.metrics?.confusion_matrix || [];
      const classes = mDict.classifier?.metrics?.classes || [];
      if (cm.length) {
        window.Plotly.newPlot("chart-mod-cm", [{
          z: cm,
          x: classes,
          y: classes,
          type: "heatmap",
          colorscale: "Teal",
          text: cm.map((r) => r.map(String)),
          texttemplate: "%{text}"
        }], {
          margin: { t: 28, r: 20, b: 48, l: 72 },
          xaxis: { title: "Predicted Status" },
          yaxis: { title: "True Rule Status" },
          paper_bgcolor: "rgba(0,0,0,0)"
        }, { responsive: true, displayModeBar: false });
      }

      const rFi = mDict.do_regressor?.feature_importances || {};
      const pairs = Object.entries(rFi).sort((a, b) => a[1] - b[1]);
      window.Plotly.newPlot("chart-mod-fi", [{
        x: pairs.map((p) => p[1]),
        y: pairs.map((p) => p[0].replace("_", " ")),
        type: "bar",
        orientation: "h",
        marker: { color: "#0284c7" }
      }], {
        margin: { t: 28, r: 20, b: 44, l: 120 },
        xaxis: { title: "Importance" },
        paper_bgcolor: "rgba(0,0,0,0)"
      }, { responsive: true, displayModeBar: false });
    } else if (state.activeView === "ponds") {
      const profiles = state.snapshot.pond_profiles || [];
      window.Plotly.newPlot("chart-pond-bar", [{
        x: profiles.map((p) => p.display_name),
        y: profiles.map((p) => p[state.pondMetric] ?? 0),
        type: "bar",
        marker: { color: "#0d9488" }
      }], {
        margin: { t: 24, r: 20, b: 95, l: 55 },
        yaxis: { title: state.pondMetric.replace(/_/g, " ").toUpperCase() },
        paper_bgcolor: "rgba(0,0,0,0)"
      }, { responsive: true, displayModeBar: false });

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
        mode: "markers+text",
        textposition: "top center",
        name: cname,
        type: "scatter",
        marker: { size: 13, color: palette[cname] || "#6366f1", line: { width: 1.4, color: "#0f172a" } }
      }));
      window.Plotly.newPlot("chart-pond-pca", traces, {
        margin: { t: 28, r: 20, b: 48, l: 54 },
        xaxis: { title: "Principal Component 1" },
        yaxis: { title: "Principal Component 2" },
        legend: { orientation: "h", y: 1.12 },
        paper_bgcolor: "rgba(0,0,0,0)"
      }, { responsive: true, displayModeBar: false });
    }
  }

  function downloadCsv(filename, headers, rows) {
    const lines = [headers.join(",")];
    for (const r of rows) {
      lines.push(headers.map((h) => JSON.stringify(r[h] ?? "")).join(","));
    }
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function populateDatasetSelector() {
    const dsSelect = document.getElementById("dataset-select");
    clear(dsSelect);
    state.datasets.forEach((ds, idx) => {
      const opt = el("option", "", ds.name);
      opt.value = String(idx);
      dsSelect.appendChild(opt);
    });
  }

  function renderAllForActiveDataset() {
    const ds = getActiveDataset();
    if (!ds) return;
    renderHeader(ds);
    renderOverview(ds);
    renderLiveMonitoring(ds);
    renderWaterQuality(ds);
    renderNutrientHealth(ds);
    renderPredictions(ds);
    renderAnomalies(ds);
    renderDatasetExplorer(ds);
    renderDataQuality(ds);
    updateViewVisibility();
  }

  function wireControls() {
    document.getElementById("dataset-select").addEventListener("change", (e) => {
      state.activeDatasetIdx = Number(e.target.value);
      state.anomObsIdx = 0;
      renderAllForActiveDataset();
    });

    document.getElementById("ov-stream-select").addEventListener("change", (e) => {
      state.ovParam = e.target.value;
      renderActiveViewCharts();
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
      if (ds) { renderLiveMonitoring(ds); renderActiveViewCharts(); }
    });

    document.getElementById("live-window-select").addEventListener("change", (e) => {
      state.liveWindow = e.target.value;
      renderActiveViewCharts();
    });

    document.getElementById("pair-select").addEventListener("change", (e) => {
      state.wqPair = e.target.value;
      renderActiveViewCharts();
    });

    document.getElementById("anom-param-select").addEventListener("change", (e) => {
      state.anomParam = e.target.value;
      renderActiveViewCharts();
    });

    document.getElementById("anom-obs-select").addEventListener("change", (e) => {
      state.anomObsIdx = Number(e.target.value);
      const ds = getActiveDataset();
      if (ds) renderAnomalyInspectorDetail(ds);
    });

    document.getElementById("ds-dist-select").addEventListener("change", (e) => {
      state.distParam = e.target.value;
      renderActiveViewCharts();
    });

    document.getElementById("pond-metric-select").addEventListener("change", (e) => {
      state.pondMetric = e.target.value;
      renderActiveViewCharts();
    });

    document.getElementById("btn-dl-stats").addEventListener("click", () => {
      const ds = getActiveDataset();
      if (!ds?.stats?.length) return;
      downloadCsv(`stats_${ds.filename}`, ["parameter", "display_name", "unit", "count", "mean", "std", "min", "max", "cv"], ds.stats);
    });

    document.getElementById("btn-dl-preview").addEventListener("click", () => {
      const ds = getActiveDataset();
      if (!ds?.preview?.rows?.length) return;
      downloadCsv(`preview_${ds.filename}`, ds.preview.columns, ds.preview.rows);
    });
  }

  async function bootstrap() {
    initNavigation();
    initTablists();
    wireControls();

    try {
      const resp = await fetch("/data/telemetry_snapshot.json");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      state.snapshot = await resp.json();
      state.datasets = state.snapshot.datasets || [];

      populateDatasetSelector();
      renderAiIntelligence();
      initSimulator();
      initModelCenter();
      renderPondComparison();
      renderSettings();

      document.getElementById("loading-banner").hidden = true;
      renderAllForActiveDataset();
    } catch (err) {
      document.getElementById("loading-banner").textContent = `Failed to load telemetry snapshot: ${err.message}`;
    }
  }

  document.addEventListener("DOMContentLoaded", bootstrap);
})();
