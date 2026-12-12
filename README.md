# AI Smart Aquaponics Control Center & ML Intelligence Platform

[![Python](https://img.shields.io/badge/Python-3.10%20--%203.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-5.18%2B-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)

An end-to-end **IoT Telemetry Analytics & Machine Learning Control Center** for closed-loop recirculating aquaponics systems. Built on **1.1M+ real historical IoT sensor readings** across 11 aquaponic ponds, the platform combines schema-harmonized data engineering, persistent multi-model ML inference, automated statistical insights, and an interactive 13-view Streamlit dashboard.

---

## Executive Summary

Aquaponics integrates **aquaculture** (fish farming) and **hydroponics** (soilless plant cultivation) in a symbiotic nitrogen cycle. Subtle water-chemistry drift—such as un-ionized ammonia spikes, pH shifts suppressing nitrifying bacteria, or hypoxic dissolved oxygen drops—can rapidly cascade into fish mortality and crop failure.

This platform transforms raw, heterogeneous IoT pond logs into actionable operational intelligence through:
- **Zero-Retrain Persistent Inference:** Pre-trained `joblib` models, `StandardScaler` transformers, and exact feature schemas are loaded from a versioned registry (`models/model_registry.json`) for instant inference without accidental model mutation.
- **Controlled Dataset Versioning & Retraining:** Newly uploaded CSVs are validated for schema compatibility and deduplicated against existing training telemetry before versioned retraining (`v1` → `v6`).
- **Interactive What-If Sandbox:** Allows operators to stress-test water chemistry parameters (`temperature`, `pH`, `dissolved_oxygen`, `ammonia`, `nitrate`, `turbidity`) through live ML models without altering production datasets.
- **Mathematically Grounded NLG Insights:** Translates Coefficient of Variation (CV), threshold violation rates, and Isolation Forest outputs into plain-English operational summaries.

---

## System Architecture

```mermaid
flowchart TD
    A["Historical & Uploaded IoT CSVs (data/*.csv)"] --> B["Dynamic Ingestion & Schema Harmonization (src/data_loader.py)"]
    B --> C["Sanitization, Deduplication & Alignment (src/preprocessing.py)"]
    C --> D["Feature Alignment & Saved Scalers (src/feature_engineering.py)"]
    C --> E["KPIs, Violations & Health Scoring (src/analysis.py, src/system_health.py)"]

    D --> F["ML Inference & Training Layer"]
    subgraph F ["Persistent ML Suite (models/)"]
        F1["Isolation Forest — Anomaly Detection"]
        F2["Random Forest Classifier — Water Quality Status"]
        F3["Random Forest Regressor — Dissolved Oxygen Prediction"]
        F4["KMeans + PCA — Pond Behavioral Cohorts"]
    end

    F --> G["NLG Insights & What-If Engine (src/insights.py, src/what_if.py)"]
    E --> G
    G --> H["13-View Interactive Control Center (app.py, src/ui_components.py)"]
```

---

## Machine Learning Pipeline & Verified Benchmarks

All persistent models are tracked in [`models/model_registry.json`](models/model_registry.json) (currently **Model v6.0 / Dataset v6**, trained across **129,325 curated multi-pond records**).

| Model | Algorithm | Features Used | Key Metrics (Observed) | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Anomaly Detector** | `IsolationForest` (`n_estimators=200`, `contamination=0.05`) + `StandardScaler` | `temperature`, `ph`, `dissolved_oxygen`, `ammonia`, `nitrate`, `turbidity` | Evaluated on `114,494` records (`5.0%` / `5,725` anomalies flagged) | Flags multivariate sensor drift, ADC disconnects, and electrical spikes |
| **Status Classifier** | `RandomForestClassifier` (rule-derived multivariate labels) | `temperature`, `ph`, `dissolved_oxygen`, `ammonia`, `nitrate`, `turbidity` | **Accuracy:** `99.99%` · **Macro F1:** `0.9999` (`10,000` test samples) | Learns multivariate partitions for `Normal`, `Warning`, and `Critical` states |
| **DO Predictor** | `RandomForestRegressor` (`n_estimators=100`, `max_depth=12`) | `temperature`, `ph`, `turbidity`, `ammonia`, `nitrate` *(DO excluded)* | **R²:** `0.3374` · **MAE:** `4.9647 mg/L` · **RMSE:** `7.5321 mg/L` (`8,000` test samples) | Estimates Dissolved Oxygen purely from auxiliary physical/chemical parameters |
| **Pond Clustering** | `KMeans` (`k=3`) + `StandardScaler` + 2D `PCA` | Aggregated pond means across all 6 core sensors | `12` pond profiles segmented into `3` behavioral cohorts | Groups ponds sharing thermal dynamics, aeration efficiency, and nitrogen loads |

> **Academic Transparency Note:** Water quality classification labels (`Normal`, `Warning`, `Critical`) are explicitly derived from biological threshold rules in [`config/thresholds.py`](config/thresholds.py) rather than manual laboratory labels. Model evaluation utilities in [`src/evaluation.py`](src/evaluation.py) strictly guard against fabricated metrics.

---

## Control Center Modules (13 Interactive Views)

[`app.py`](app.py) delivers a unified Streamlit + Plotly operational workspace with **Presentation Mode** and **Project Explanation Mode** toggles:

1. **Overview (`🏠 Overview`):** Composite System Health Score (0–100) weighted across Water Quality Compliance (40%), ML Anomaly Status (25%), Sensor Stability (20%), and Data Quality (15%).
2. **Live Monitoring (`📡 Live Monitoring`):** Interactive sensor time-series streams with shaded optimal biological bands and parameter sparklines.
3. **Water Quality (`💧 Water Quality`):** Per-parameter threshold compliance auditing and violation breakdowns.
4. **Plant & Nutrient Health (`🌱 Plant & Nutrient Health`):** Dual-axis hydroponic nutrient balance diagnostics tracking nitrate-to-ammonia dynamics.
5. **AI Intelligence (`🤖 AI Intelligence`):** Automated Natural Language Generation (NLG) insights derived from Coefficient of Variation (CV) and model telemetry.
6. **Predictions (`📈 Predictions`):** Dissolved Oxygen regression diagnostics, feature importance rankings, and actual-vs-predicted 1:1 scatter plots.
7. **Anomaly Explorer (`🔍 Anomaly Explorer`):** Isolation Forest anomaly timeline, normalized anomaly scores, and per-feature deviation attribution.
8. **What-If Simulator (`🧪 What-If Simulator`):** Real-time biological risk and ML inference sandbox (`src/what_if.py`) with zero side effects on stored data.
9. **Dataset Explorer (`📊 Dataset Explorer`):** Interactive data previews, summary statistics, missingness audits, distribution histograms, and CSV exports.
10. **Model Center (`🧠 Model Center`):** Model registry inspection, duplicate-row audit preview (`preview_dataset_addition`), and controlled dataset-append retraining (`append_verified_dataset_and_retrain`).
11. **Pond Comparison (`🏊 Pond Comparison`):** Cross-pond KMeans behavioral clustering and 2D PCA cohort projection.
12. **Data Quality (`🧹 Data Quality`):** Automated sanitization diagnostics (`inf`/`NaN` handling, timestamp continuity, duplicate detection).
13. **System & Settings (`⚙️ System & Settings`):** Centralized biological boundary reference and operational disclaimers.

---

## Biological Monitoring Thresholds

Configured in [`config/thresholds.py`](config/thresholds.py):

| Parameter | Safe Range | Warning Margin | Critical Condition | Unit |
| :--- | :---: | :---: | :---: | :---: |
| **Temperature** | `22.0 – 30.0` | `± 2.0` | `< 20.0` or `> 32.0` | `°C` |
| **pH** | `6.5 – 8.0` | `± 0.5` | `< 6.0` or `> 8.5` | `—` |
| **Dissolved Oxygen** | `5.0 – 40.0` | `± 5.0` | `< 0.0` or `> 45.0` | `mg/L` |
| **Ammonia (NH₃)** | `0.0 – 1.0` | `+ 1.0` | `> 2.0` | `mg/L` |
| **Nitrate (NO₃⁻)** | `0.0 – 150.0` | `+ 50.0` | `> 200.0` | `mg/L` |
| **Turbidity** | `0.0 – 100.0` | `+ 20.0` | `> 120.0` | `NTU` |

---

## Project Structure

```text
.
├── app.py                              # 13-view Streamlit Control Center dashboard
├── vercel.json                         # Vercel static deployment configuration (serves public/)
├── requirements.txt                    # Python package dependencies
├── LICENSE                             # MIT License
├── README.md                           # Architecture, benchmarks & setup guide
├── public/                             # Vercel-ready interactive Control Center (HTML/CSS/JS + Plotly.js)
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── data/telemetry_snapshot.json    # Precomputed multi-pond telemetry & ML outputs (~943 KB)
├── scripts/
│   └── export_vercel_data.py           # Re-generates public/data/telemetry_snapshot.json from CSVs & models
├── config/
│   ├── __init__.py
│   └── thresholds.py                   # Centralized biological thresholds & status rules
├── data/                               # 11 historical IoT pond CSVs + combined training set
│   ├── IoTpond1.csv ... IoTPond12.csv
│   └── combined_training_data.csv
├── models/                             # Serialized joblib artifacts, scalers & version registry
│   ├── model_registry.json
│   ├── feature_config.json
│   ├── isolation_forest.joblib
│   ├── water_quality_classifier.joblib
│   ├── do_regressor.joblib
│   └── kmeans.joblib
├── notebooks/                          # Reproducible training & hyperparameter tuning notebooks
│   ├── Aquaponics_ML_Training.ipynb
│   ├── Aquaponics_Hyperparameter_Tuning.ipynb
│   ├── training.ipynb
│   └── hyperparameter_tuning.ipynb
└── src/
    ├── __init__.py
    ├── data_loader.py                  # Dynamic CSV discovery & header canonicalization
    ├── preprocessing.py                # Sanitization, deduplication & date filtering
    ├── feature_engineering.py          # Training/inference feature schema & scaler alignment
    ├── analysis.py                     # Summary statistics, KPIs & violation counters
    ├── anomaly_detection.py            # Isolation Forest training, scoring & visualization
    ├── classification.py               # Rule-derived Random Forest water quality classifier
    ├── prediction.py                   # Dissolved Oxygen Random Forest regressor
    ├── clustering.py                   # Multi-pond KMeans clustering & PCA projection
    ├── evaluation.py                   # Strict ground-truth classification/regression metrics
    ├── model_loader.py                 # Persistent model & registry loader
    ├── model_training.py               # End-to-end training & versioned dataset retraining
    ├── system_health.py                # Composite health score, alerts & data quality audit
    ├── insights.py                     # CV-based Natural Language Insight generator
    ├── what_if.py                      # Non-mutating What-If ML simulation engine
    ├── ui_components.py                # Control-room CSS, gauges, sparklines & Plotly charts
    └── utils.py                        # Theme helpers, CSV export & DataFrame sanitizers
```

---

## Quickstart

### 1. Clone the Repository
```bash
git clone https://github.com/saisidarth/smart-aquaponics-ai.git
cd smart-aquaponics-ai
```

### 2. Create & Activate a Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the Control Center
```bash
streamlit run app.py
```
The dashboard launches at `http://localhost:8501`.

### 5. Deploy Interactive Web Dashboard to Vercel
The `public/` directory contains a zero-build static interactive dashboard powered by precomputed real telemetry and ML inference outputs (`public/data/telemetry_snapshot.json`), configured via [`vercel.json`](vercel.json):
- Import `saisidarth/smart-aquaponics-ai` on [Vercel](https://vercel.com/new) (Framework Preset: **Other** / automatic from `vercel.json`) and click **Deploy**.
- To refresh the static telemetry snapshot after retraining models or adding pond CSVs:
  ```bash
  python scripts/export_vercel_data.py
  ```

---

## Engineering & Roadmap Notes

- **Implemented:** Multi-pond dynamic CSV discovery, automated data sanitization, persistent 4-model ML pipeline, versioned dataset ingestion with duplicate protection, interactive What-If simulation, and offline CSV telemetry export.
- **Planned Expansion:** Edge microcontroller telemetry via ESP32/Raspberry Pi over MQTT, automated aeration/dosing relay actuation, temporal sequence forecasting (LSTM/GRU), and cloud IoT deployment.

---

## License & Disclaimer

Released under the [MIT License](LICENSE). All automated threshold and ML evaluations provide operational engineering awareness and do not constitute certified veterinary or biological guarantees.
