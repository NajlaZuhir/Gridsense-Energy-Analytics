# Gridsense-Energy-Analytics
Machine learning-powered electricity consumption analytics. Forecast hourly electricity consumption 24 hours ahead with XGBoost, flag unusual readings with Isolation Forest, and explain forecasts with SHAP.

## Technology Stack

- **Language:** Python
- **Data processing:** Pandas
- **Numerical computing:** NumPy
- **Machine learning:** scikit-learn
- **Forecasting model:** XGBoost
- **Anomaly detection:** Isolation Forest
- **Model explainability:** SHAP
- **Data formats:** TSF, CSV, and Parquet via PyArrow
- **Visualization:** Matplotlib and Plotly in the Jupyter notebooks
- **Development environment:** Jupyter Notebook and Python CLI

## Two Types of Forecasting Models
- **Per-client model:** Trains one XGBoost model per meter. It uses that meter’s past readings to predict its next 24 hours of electricity use.
- **Global model (V2):** Trains one XGBoost model on 10 representative meters. It scales each meter’s readings so high-usage meters don’t dominate training, then converts predictions back to kW.
    - Used K-means to form 10 clusters and selected the actual meter closest to each cluster centroid. The selection process is documented in the [meter selection notebook](experiments/per_meter_vs_global.ipynb).
 
## Forecasting Results

Test errors are averaged equally across the 10 representative meters. Lower is better.

| XGBoost model | Test MAE (kW) | Test RMSE (kW) |
| --- | ---: | ---: |
| Per-client | **187.47** | **317.69** |
| Global V1 — Raw consumption | 198.37 | 331.05 |
| Global V2 — Normalized per meter | 191.79 | 318.85 |

Per-meter normalization reduced the global model’s MAE by **3.3%**. Compared with the per-client models, Global V2 had lower MAE on 3 of 10 meters (T201, T279, and T317).

See the [meter selection notebook](experiments/representative_meter_selection.ipynb) for how the 10 meters were chosen. The [global model comparison script](experiments/compare_global_v1_v2.py) generates the V1 and V2 test metrics.

## Project Structure

```text
src/
├── main.py                       # CLI entry point
├── preprocessing.py              # Raw TSF loading, cleaning, and validation
├── features.py                   # Forecasting and anomaly feature engineering
├── data_split.py                 # Per-client, global, and anomaly data splits
├── train.py                      # Shared XGBoost model creation and retraining
├── evaluate.py                   # Shared forecasting metrics
├── per_client_forecast.py        # Component 1 — Electricity Consumption Forecasting - Per-client training and 24-hour forecasting
├── global_preprocessing.py       # Global dataset preparation and normalization
├── global_forecast.py            # Component 1 — Electricity Consumption Forecasting - Normalized global pipeline
├── anomalies.py                  # Component 2 — Anomaly Detection - with Isolation Forest
└── explain.py                    # Component 3 — Explainable AI - SHAP model explanations
```

## Run a specific pipeline:

| Task | Command |
| --- | --- |
| Train separate models for all 10 selected meters | `python src/main.py --mode per-client` |
| Train one meter from the dataset. Pass `--meter-id`| `python src/main.py --mode per-client --meter-id T39` |
| Train the shared Global model for 10 selected representative meters | `python src/main.py --mode global` |
| Forecast with the saved Global model for a meter | `python src/main.py --mode predict --model global --meter-id T39` |
| Detect anomalies for a meter | `python src/main.py --mode anomalies --meter-id T39` |
| Explain a saved per-meter model | `python src/main.py --mode explain --meter-id T39` |
| Train both model types, detect anomalies, and run SHAP | `python src/main.py --mode all` |


