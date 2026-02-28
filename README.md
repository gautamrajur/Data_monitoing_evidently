# Data Monitoring with Evidently AI — California Housing

**MLOps Lab: Data Drift Monitoring**

This project is a modified version of the [MLOps Lab1 by Ramin Mohammadi](https://github.com/raminmohammadi/MLOps/blob/main/Labs/Data_Labs/Data_Monitoring/Evidently_AI/Lab1.ipynb), with significant changes to the dataset, model, drift-split strategy, and monitoring reports.

---

## What's Different from the Original Lab

| Aspect | Original Lab | This Lab |
|--------|-------------|----------|
| **Dataset** | Adult (Census Income) from OpenML | California Housing from sklearn |
| **Task type** | Binary Classification | Regression |
| **ML Model** | None (no model trained) | RandomForestRegressor |
| **Drift split** | By education level filter | Geographic: Northern vs Southern CA |
| **Evidently reports** | `DataDriftPreset` only | `DataQualityPreset` + `DataDriftPreset` + `RegressionPreset` |
| **Cloud integration** | Evidently CloudWorkspace | Local HTML exports only |

---

## Scenario

We simulate a **real-world covariate shift** scenario:

- A `RandomForestRegressor` is trained on **Northern California** housing data (Bay Area, Sacramento — Latitude ≥ 37).
- The model is then deployed to serve predictions for **Southern California** (Los Angeles, San Diego — Latitude < 37).
- Evidently AI monitors the resulting data drift and performance degradation.

This mirrors a common production problem: a model trained in one geographic or temporal context deployed to a shifted distribution.

---

## Notebook Structure

| Section | Description |
|---------|-------------|
| 1. Install Dependencies | `pip install evidently scikit-learn pandas numpy matplotlib seaborn` |
| 2. Imports | Dual-API import for Evidently 0.4.x and 0.5+ |
| 3. Load Dataset | `fetch_california_housing()` from sklearn |
| 4. EDA | Geographic scatter plot, target distribution |
| 5. Geographic Split | Northern CA (reference) vs Southern CA (current) |
| 6. Train Model | `RandomForestRegressor` on reference data |
| 7. Prepare Evidently Data | Add `target` and `prediction` columns |
| 8. DataQuality Report | Column stats, missing values, distributions |
| 9. DataDrift Report | KS-test / PSI drift detection per feature |
| 10. Regression Report | RMSE, MAE, R², error analysis |
| 11. Combined Report | All three presets in one dashboard |
| 12. Export HTML | Saves reports to `reports/` directory |
| 13. Custom Analysis | Manual drift summary + visualizations |
| 14. Conclusions | Findings and monitoring recommendations |

---

## Setup & Run

```bash
# Clone the repo
git clone <your-repo-url>
cd DataMonitoring_EvidentlyAI

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter
jupyter notebook Lab1_California_Housing.ipynb
```

---

## Key Findings

- **Latitude, Longitude, HouseAge, and AveOccup** show the largest distribution shifts between Northern and Southern California.
- Model **RMSE increases** when applied to Southern CA data (out-of-distribution performance degradation).
- Evidently's `RegressionPreset` visually confirms error distribution widening and increased underestimation in warmer southern markets.

---

## Generated Reports

After running the notebook, HTML reports are saved to `reports/`:

- `reports/data_quality_report.html` — Column-level statistics comparison
- `reports/data_drift_report.html` — Feature drift detection summary
- `reports/regression_report.html` — Model performance monitoring dashboard

---

## References

- [Original Lab (Ramin Mohammadi)](https://github.com/raminmohammadi/MLOps/blob/main/Labs/Data_Labs/Data_Monitoring/Evidently_AI/Lab1.ipynb)
- [Evidently AI Documentation](https://docs.evidentlyai.com)
- [California Housing Dataset (sklearn)](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html)
