# Predicting Service-Level Breaches in a Digital Payment Gateway (SET 11)

End-to-end MLOps project: synthetic data (V1/V2) -> versioned splits -> feature store -> tuned models tracked in MLflow ->
Prefect automation -> GitHub Actions tests -> FastAPI serving -> `predict.py` batch scoring -> PDF report.

## Quick start
```bash
pip install -r requirements.txt
jupyter notebook SLA_Breach_MLOps.ipynb      # Run All - produces every artefact
```
Or from the command line:
```bash
python flow.py                                # Prefect: data -> features -> train -> evaluate -> register -> freeze
pytest -v                                     # valid + invalid input tests (same as CI)
uvicorn api:app --port 8000                   # GET /health, POST /predict
python predict.py --input new.csv --output preds.csv
python make_report.py                         # report/SLA_Breach_MLOps_Report.pdf
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Layout
| Path | Purpose |
|---|---|
| `generate_data.py`, `slapipe/data.py` | Synthetic data generator (V1 seed 42 / 800 rows, V2 seed 43 / 400 rows) |
| `data/raw/v1_normal.csv`, `v2_changed.csv` | Raw datasets; `data/data_manifest.json` holds MD5 hashes/seeds; `data/splits.csv` the 60/20/20 split (seed 21) |
| `slapipe/features.py`, `feature_store.py` | Derived features + reusable feature file (`feature_store/sla_features.csv`, `feature_registry.json`) |
| `slapipe/pipeline.py` | Preprocessing pipeline, feature-set comparison, training/tuning, MLflow logging, registry, test evaluation, freeze |
| `flow.py` | Prefect flow automating the whole workflow |
| `mlflow.db`, `mlartifacts/` | MLflow tracking + model registry (`sla_breach_model@champion`) |
| `models/final_pipeline.joblib` | **Frozen** fitted preprocessing + model pipeline (SHA-256 in `model_metadata.json`) |
| `api.py` | FastAPI app (`/predict`, `/health`) |
| `predict.py` | CLI: `--input` CSV -> `--output` CSV with `record_id,prediction` |
| `tests/`, `.github/workflows/ci.yml` | pytest suite + GitHub Actions |
| `reports/`, `report/` | Metrics CSVs, figures, logs, API outputs; final PDF report and `evidence/` screenshots |

## Design notes
* `record_id` is an identifier only; the pipeline receives just the 8 raw columns.
* One sklearn `Pipeline` (`FeatureEngineer` -> `StandardScaler` -> model) is fitted on training data only and used everywhere,
  so training and inference transformations are identical.
* Feature sets compared on validation data; models: Logistic Regression (baseline + tuned), Random Forest, HistGradientBoosting, SVC.
  Selection = highest **validation** macro-F1 among the tuned candidates; the locked test split is used only afterwards (V1, V2 and pooled).
* Labels contain N(0, 0.09^2) noise, so accuracy is capped by the noise level (roughly 80-85 %); V2 is harder because many records sit near the threshold.
* API validation: negative `requests_per_second` and `cpu_utilization` outside 10-100 return HTTP 422.
