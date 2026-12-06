# Forecasting Application-Layer Web Attack Spikes from Geopolitical News (Cloudflare Radar & GDELT)

An empirical time-series forecasting study testing whether daily geopolitical conflict and tone indicators from **GDELT 2.0** improve short-term predictions of application-layer (Layer 7) mitigation spikes on **Cloudflare Radar** across **Ukraine (`UA`)**, **Israel (`IL`)**, and **Germany (`DE`)** from **2022 to 2025**.

---

## Key Findings

* **Weakening Spike Persistence:** Next-day continuation after a `High` spike day dropped sharply from **67% in 2022** to **43% in 2023** and **22% in 2024–2025**, shifting recent anomalies toward isolated single-day onsets.
* **Data-Quality & Structural Adjustments:** Identified a 25% baseline ceiling effect in early-2022 Radar shares for Israel (restricting evaluation to `2022-07-07` onward) and a 17-day ingestion outage in GDELT (`2025-06-15` to `2025-07-01`), yielding **4,062 complete country-days**.
* **Null Result on News Features:** Across purged temporal splits (`2023` and `2024–2025`) and 14-day block bootstrapping, adding 14 GDELT conflict and tone features (`M1` logistic regression and `M2` gradient-boosted trees) yields **no statistically significant gain in PR-AUC** over a traffic-only baseline (`M0`).

---

## Summary Results (Pooled Across Countries, All Days)

| Horizon | Test Period | Prevalence | Ladder Rule | M0 (Traffic) | M1 (+ News) | M2 (Trees) | M1 − M0 (95% CI) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 day** | 2023 (`Fold A`) | 0.062 | 0.275 | **0.288** | 0.280 | 0.269 | −0.009 (−0.045, +0.025) |
| **1 day** | 2024–2025 (`Fold B`) | 0.019 | 0.087 | **0.119** | 0.107 | 0.079 | −0.012 (−0.045, +0.015) |
| **3 days** | 2023 (`Fold A`) | 0.063 | 0.111 | **0.136** | 0.111 | 0.119 | −0.026 (−0.078, +0.018) |
| **3 days** | 2024–2025 (`Fold B`) | 0.019 | 0.028 | 0.039 | **0.042** | 0.026 | +0.003 (−0.013, +0.019) |

---

## Pipeline Overview

1. **Data Extraction (`sql/gdelt_daily_events.sql`):** Aggregates daily CAMEO conflict ratios (`QuadClass 3 & 4`), protest counts, Goldstein scale, and media tone from `gdelt-bq.gdeltv2.events` using system ingestion timestamps (`DATEADDED`) to prevent look-ahead leakage.
2. **Labeling & Feature Engineering (`src/define_spike.py`, `src/make_features.py`):** Computes 8-week same-weekday median baselines, assigns `Low` / `Medium` / `High` labels, and builds 11 traffic-history features plus 14 lagged country and regional (`REG_EEU`, `REG_MEA`) news features.
3. **Modeling & Validation (`src/m0_baseline.py`, `src/m1_news.py`):** Evaluates L2-regularised logistic regression (`M0`, `M1`) and `HistGradientBoostingClassifier` (`M2`) using `h`-day purged temporal splits and 1,000-iteration 14-day block bootstrap confidence intervals.

---

## How to Reproduce

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run baseline and news-augmented models
python src/m0_baseline.py
python src/m1_news.py
```

Full methodology, descriptive figures, and hypothesis evaluations are available in [`report/full_report.pdf`](report/full_report.pdf).
