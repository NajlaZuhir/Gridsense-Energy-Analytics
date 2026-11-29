# Gridsense-Energy-Analytics
Machine learning-powered electricity consumption analytics featuring 24-hour forecasting, anomaly detection, and SHAP-based explainability.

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

# Results & Model Comparison
Evaluated individual XGBoost models and two global models across 10 selected electricity meters using chronological train, validation, and test splits.
- Individual models achieved the best overall test performance.
- Global V2, using client-level normalization, improved on Global V1 (using raw consumption values (kW) and achieved lower MAE for 3 of 10 clients.
- Individual models remained better for the other 7 clients.
Conclusion: Client-specific models performed best overall, while normalization made the global model more competitive. These results apply to the 10 selected clients.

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

## Run the Project

Run a specific pipeline:

```powershell
python src/main.py --mode per-client
python src/main.py --mode per-client --meter-id T39
python src/main.py --mode global
python src/main.py --mode anomalies --meter-id T39
python src/main.py --mode explain --meter-id T39
```

Run every pipeline:

```powershell
python src/main.py --mode all
```

The per-client pipeline trains one model per selected meter by default. Pass `--meter-id` to train one meter from the dataset. The global pipeline trains normalized models across all selected meters. Anomaly detection and SHAP explanations can be run for a specific meter using `--meter-id` (default: `T1`).

### Forecast with a saved model

```powershell
python src/main.py --mode predict --model per-client --meter-id T6
python src/main.py --mode predict --model global --meter-id T39
```

Prediction uses the cleaned Parquet file from training and prints 24 hourly predictions in kW after the latest completed day for the meter. The per-client option requires the saved model for that meter. The global option supports meters included in the saved global model's normalization file.
