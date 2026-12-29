# perfume-ml-v2-novaxll

Flask and Gunicorn service for predicting fragrance longevity in hours from perfume attributes (`brand`, `type`, `category`, `target_audience`). It serves models trained on 25%, 50%, and 100% dataset slices and includes a GitHub Actions workflow (`ml_ci_cd.yml`) to retrain models and publish updated Docker images.

## Project Structure

```text
perfume-ml-v2-novaxll/
├── .github/workflows/
│   └── ml_ci_cd.yml
├── data/
│   ├── Perfumes_dataset.csv
│   ├── perfumes_100.csv
│   ├── perfumes_50.csv
│   └── perfumes_25.csv
├── experiments/
│   ├── 01_explore.py ... 07_error_reduction.py
│   ├── arbol_decision_simple.py
│   ├── arbol_random_forest.py
│   ├── evaluacion_mae.py
│   ├── pipelines_comparativa.py
│   └── xgboost_model.py
├── model/
│   ├── train.py
│   ├── metrics.json
│   └── model_{100,50,25}.pkl
├── tests/
│   └── test_api.py
├── app.py
├── Dockerfile
├── Procfile
└── requirements.txt
```

## Model Summary

Categorical longevity labels (`Light`, `Medium`, `Strong`, `Very Strong`) are mapped to `3`, `6`, `9`, and `12` hours. `model/train.py` trains `DecisionTreeRegressor(max_leaf_nodes=150, random_state=1)` on an 80/20 split and saves validation metrics to `model/metrics.json`:

| Dataset Slice | Artifact | Valid Rows | Validation MAE (hrs) |
|---|---|---:|---:|
| 100% (active) | `model/model_100.pkl` / `model.pkl` | 1,003 | 0.7921 |
| 50% | `model/model_50.pkl` | 502 | 1.0274 |
| 25% | `model/model_25.pkl` | 251 | 1.2196 |

Offline comparisons against `RandomForestRegressor` and `XGBRegressor` live under `experiments/`.

## API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Web UI for querying models and triggering retraining |
| `GET` | `/health` | Returns loaded model keys (`200` when ready, `503` if degraded) |
| `POST` | `/predict` | Runs inference and returns prediction, MAE, and row count |
| `POST` | `/score` | Alias for `/predict` |
| `POST` | `/retrain` | Sends a `repository_dispatch` (`ml_ci_cd`) event to GitHub Actions |

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "dataset": "100",
    "brand": "Dior",
    "type": "EDP",
    "category": "Floral",
    "target_audience": "Women"
  }'
```

## Running Locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python model/train.py
gunicorn app:app --bind 0.0.0.0:8000
```

Run tests:

```bash
pytest -v
```

Run with Docker:

```bash
docker build -t perfume-ml .
docker run -p 8080:80 perfume-ml
```

## CI/CD Workflow

`.github/workflows/ml_ci_cd.yml` runs on pushes to `main`/`master` and on `repository_dispatch` (`ml_ci_cd`). It installs `requirements.txt`, optionally downloads a replacement CSV from `client_payload.dataseturl`, runs `python model/train.py`, and builds and pushes Docker images tagged with `:<sha>` and `:latest`.

## Next Steps

- Serialize a single scikit-learn `Pipeline` (`ColumnTransformer` + `OneHotEncoder(handle_unknown="ignore")`) in `model/train.py` instead of `pd.get_dummies` + manual reindexing.
- Add `pytest` execution as a CI check before pushing Docker images.
- Restrict CORS, add authentication and a repository allowlist to `/retrain`, and sync the active model artifact with post-push deployment hooks.
- Split the inline HTML/JS in `app.py` into `templates/` and `static/`.
- Benchmark tuned `XGBRegressor` / `RandomForestRegressor` and ordinal classification with cross-validation.
