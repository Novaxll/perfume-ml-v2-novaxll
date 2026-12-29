# Perfume Longevity ML — Web App, REST API & MLOps Pipeline

An end-to-end **Machine Learning & MLOps** web application built with **Python, Flask, Gunicorn, scikit-learn, Pandas, Docker, and GitHub Actions**. It predicts fragrance longevity (in hours) from perfume attributes, lets users compare models trained on different dataset sizes (`25%`, `50%`, `100%`), and triggers automated remote model retraining and Docker image publishing via GitHub Actions.

---

## Architecture

```mermaid
flowchart LR
    UI["Web UI (GET /)"] -->|"POST /predict or /score"| API["Flask + Gunicorn (app.py)"]
    API -->|"Feature alignment"| MODELS["Serialized Models (.pkl)<br/>100% / 50% / 25%"]
    MODELS -->|"JSON: prediction, mae, rows"| UI
    UI -->|"POST /retrain"| GHA["GitHub Actions<br/>(repository_dispatch: ml_ci_cd)"]
    GHA -->|"wget CSV + python model/train.py"| TRAIN["Retrain & Update metrics.json"]
    TRAIN -->|"docker build & push"| HUB["Docker Hub (:sha & :latest)"]
```

---

## Model & Evaluation Metrics

The dataset (`Perfumes_dataset.csv`, **1,003** valid rows after cleaning) maps categorical longevity labels (`Light`, `Medium`, `Strong`, `Very Strong`) to numeric hours (`3`, `6`, `9`, `12`) and uses four categorical features: `brand`, `type`, `category`, and `target_audience`.

Production models are trained in `model/train.py` using `DecisionTreeRegressor(max_leaf_nodes=150, random_state=1)` on an 80/20 train-validation split, following hyperparameter sweeps and algorithm comparisons against **Random Forest** and **XGBoost** in the experimentation scripts (`05_tree_optimization.py`, `06_advanced_pipelines.py`, `07_error_reduction.py`, `xgboost_model.py`).

| Dataset Slice | Artifact | Valid Rows | Validation MAE (hours) |
|---|---|---:|---:|
| **100% (Active)** | `model/model_100.pkl` / `model.pkl` | 1,003 | **0.7921** |
| **50%** | `model/model_50.pkl` | 502 | **1.0274** |
| **25%** | `model/model_25.pkl` | 251 | **1.2196** |

Metrics are stored in `model/metrics.json` and returned alongside every prediction.

---

## API Endpoints (`app.py`)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Interactive web interface for testing predictions across dataset slices (`100%`, `50%`, `25%`) and dispatching remote retraining jobs. |
| `POST` | `/predict` (alias `/score`) | Runs longevity inference against the selected model and returns the predicted hours plus model MAE and training row count. |
| `POST` | `/retrain` | Dispatches a `repository_dispatch` (`event_type: "ml_ci_cd"`) event to GitHub Actions to retrain and publish a new Docker image. |

### Example `/predict` Request & Response

```bash
curl -X POST http://localhost:80/predict \
  -H "Content-Type: application/json" \
  -d '{
    "dataset": "100",
    "brand": "Dior",
    "type": "EDP",
    "category": "Floral",
    "target_audience": "Women"
  }'
```

```json
{
  "prediction": [8.42],
  "score": 8.42,
  "dataset_used": "100",
  "mae": 0.7921,
  "rows": 1003
}
```

---

## Project Structure

```text
perfume-ml-v2-novaxll/
├── .github/workflows/
│   └── ml_ci_cd.yml             # Automated train + Docker Hub build/push workflow
├── data/
│   ├── Perfumes_dataset.csv     # Primary cleaned dataset
│   ├── perfumes_100.csv         # 100% slice (1,003 valid rows)
│   ├── perfumes_50.csv          # 50% slice (502 valid rows)
│   └── perfumes_25.csv          # 25% slice (251 valid rows)
├── model/
│   ├── train.py                 # Training script generating .pkl artifacts & metrics.json
│   ├── metrics.json             # Validation MAE & row counts per slice
│   └── model_{100,50,25}.pkl    # Serialized DecisionTreeRegressor models
├── app.py                       # Flask API + embedded interactive UI
├── Dockerfile                   # Python 3.11-slim + Gunicorn container
├── Procfile                     # PaaS entry point (web: gunicorn app:app)
├── requirements.txt             # Runtime dependencies
└── 01_explore.py ... xgboost_model.py  # Offline EDA, tuning & model comparison scripts
```

---

## Running Locally

### Python (Virtual Environment)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Retrain models locally (optional; pre-trained artifacts are included)
python model/train.py

# Start production WSGI server
gunicorn app:app --bind 0.0.0.0:8000
```

Then open `http://localhost:8000`.

### Docker

```bash
docker build -t perfume-ml .
docker run -p 8080:80 perfume-ml
```

Then open `http://localhost:8080`.

---

## CI/CD & Remote Retraining (`.github/workflows/ml_ci_cd.yml`)

Triggered on pushes to `main`/`master` or via `repository_dispatch` (`ml_ci_cd`):
1. Installs Python 3.11 and dependencies from `requirements.txt`.
2. Optionally downloads an updated dataset CSV when `client_payload.dataseturl` is provided.
3. Runs `python model/train.py` to regenerate model artifacts and `model/metrics.json`.
4. Builds and pushes tagged (`:<sha>` and `:latest`) Docker images to Docker Hub.

---

## Planned Engineering Roadmap

- [ ] **Unified `scikit-learn` Inference Pipeline:** Migrate `model/train.py` from `pd.get_dummies(..., drop_first=True)` to a serialized `ColumnTransformer` + `OneHotEncoder(handle_unknown="ignore")` `Pipeline` (already prototyped in `06_advanced_pipelines.py`) to prevent unseen-category / casing mismatches and schema leakage.
- [ ] **Automated Test Suite & CI Quality Gate:** Add `pytest` unit and API integration tests (input validation, `/predict` edge cases, model loading, and training pipeline checks) enforced in GitHub Actions prior to Docker publishing.
- [ ] **Retrain Pipeline Hardening & Sync:** Restrict CORS, authenticate `/retrain` with a server-side repository allowlist, align active model serving with newly retrained artifacts, and wire an automated post-push redeploy hook.
- [ ] **Model & Evaluation Expansion:** Benchmark ordinal classification alongside tuned `RandomForestRegressor` / `XGBRegressor` using k-fold cross-validation (MAE, RMSE, R²) and separate offline experiment scripts into an `experiments/` directory.
- [ ] **API & UI Polish:** Extract frontend templates/assets out of `app.py` into `templates/` + `static/`, add OpenAPI documentation, and introduce a `/health` endpoint for container readiness checks.
