# Swasthya ML Platform

Swasthya is a multi-model health analytics repository that combines Python-based forecasting workflows with a Rust inference service. The codebase focuses on Chennai-centric public health prediction use cases, including dengue, diarrhea, typhoid, and ward-level emergency demand forecasting.

The repository is organized around two responsibilities:

- offline model development in Python
- online inference delivery in Rust using ONNX Runtime

The result is a practical split between experimentation and deployment: training happens in Python with scikit-learn, while low-latency serving for selected models happens through a small HTTP API written in Rust.

## What This Repository Contains

| Area | Purpose | Status |
| --- | --- | --- |
| `swasthya/dengue` | Dengue case forecasting pipeline | Python training and local prediction available |
| `swasthya/diarrhea` | Diarrhea case forecasting pipeline | Python training, local prediction, ONNX serving path available |
| `swasthya/typhoid` | Typhoid case forecasting pipeline | Python training, local prediction, ONNX serving path available |
| `swasthya/Emergency_Demand` | Ward-level emergency demand analysis and forecast artifacts | Forecast outputs and notebook present |
| `swasthya/ml_inference_server` | Rust HTTP service for ONNX inference | Active implementation |
| `swasthya/script.py` | Utility to convert scikit-learn `.pkl` models to ONNX | Active utility |

## Architecture

The architecture below is intentionally kept simple so GitHub renders it cleanly and consistently.

```mermaid
flowchart LR
    A[CSV datasets] --> B[Python training scripts]
    B --> C[scikit-learn models]
    B --> D[model_metadata.json]
    C --> E[PKL artifacts]
    E --> F[ONNX conversion utility]
    F --> G[ONNX models]
    G --> H[Rust inference server]
    I[Clients or scripts] --> H
    H --> J[JSON predictions]
```

### Inference Request Flow

```mermaid
sequenceDiagram
    participant Client
    participant Server as Rust API
    participant ORT as ONNX Runtime

    Client->>Server: POST /predict/diarrhea or /predict/typhoid
    Server->>Server: validate or normalize features
    Server->>ORT: run model session
    ORT-->>Server: output tensor
    Server-->>Client: JSON prediction
```

## Repository Layout

```text
.
├── README.md
└── swasthya/
    ├── pyproject.toml
    ├── main.py
    ├── script.py
    ├── dengue/
    ├── diarrhea/
    ├── typhoid/
    ├── Emergency_Demand/
    ├── ml_inference_server/
    └── onnx/
```

## Python Workspace

The Python workspace is defined in `swasthya/pyproject.toml`. It currently declares Python `>=3.13` and uses the following core libraries:

- `pandas` and `numpy` for data processing
- `scikit-learn` for model training
- `joblib` for artifact persistence
- `skl2onnx`, `onnx`, and `onnxruntime` for model conversion and runtime interoperability
- `scipy` for randomized hyperparameter search distributions

## Model Families

### Dengue Forecasting

The dengue workflow predicts expected case counts using a `RandomForestRegressor` trained on weather, mosquito-risk, location, and previous-case history. The training script performs the following steps:

- loads `synthetic_chennai_dengue_dataset.csv`
- label-encodes `zone_name`
- clips extreme previous-month case counts at the 99th percentile
- creates a `prev_month_cases_log` feature for stability
- tunes the forest with `RandomizedSearchCV`
- saves the trained model, encoder, and metadata

Primary features used by the trained dengue model:

- `year`
- `month`
- `zone_id`
- `zone_encoded`
- `rainfall_mm`
- `temperature_c`
- `humidity_percent`
- `mosquito_index`
- `prev_month_cases_log`

Artifacts produced in the dengue folder include:

- `dengue_prediction_model.pkl`
- `zone_encoder.pkl`
- `model_metadata.json`

The local inference script also adds input safety behavior:

- clips values to training-time ranges when metadata is available
- computes `mosquito_index` automatically if missing
- falls back safely if an unknown zone name is supplied

### Diarrhea Forecasting

The diarrhea workflow follows the same overall structure as dengue, but uses sanitation and water-quality indicators instead of mosquito-risk variables. It trains a `RandomForestRegressor` and stores model metadata for bounded inference.

Primary features:

- `year`
- `month`
- `zone_id`
- `zone_encoded`
- `rainfall_mm`
- `temperature_c`
- `water_quality_index`
- `sanitation_index`
- `prev_month_cases_log`

The diarrhea path is also one of the two models wired into the Rust inference server.

### Typhoid Forecasting

The typhoid pipeline mirrors the same modeling pattern and focuses on environmental and hygiene signals that are more relevant for food- and water-borne disease spread.

Primary features:

- `year`
- `month`
- `zone_id`
- `zone_encoded`
- `rainfall_mm`
- `temperature_c`
- `water_quality_index`
- `food_hygiene_index`
- `prev_month_cases_log`

The typhoid path is also exported to ONNX and exposed through the Rust API.

### Emergency Demand Forecasting

The `Emergency_Demand` area is different from the disease folders. It is currently organized around analysis and output artifacts rather than a complete training-and-serving loop.

Available assets include:

- `notebooks/Emergency_Demand_EDA.ipynb` for exploratory analysis
- `outputs/ward_emergency_forecast.csv`
- `outputs/ward_emergency_forecast_full.csv`
- `outputs/ward_emergency_forecast.pkl`
- `outputs/ward_emergency_metrics.csv`

This suggests a ward-level demand forecasting workflow that has already generated forecast outputs and serialized results, but it is not currently integrated into the Rust HTTP inference service.

## Training Workflow

All three disease pipelines use a similar training pattern:

1. Read a CSV dataset from the disease folder.
2. Encode geographic categories with `LabelEncoder`.
3. Build engineered features from environmental and previous-case history.
4. Split into train and test sets.
5. Tune a `RandomForestRegressor` with `RandomizedSearchCV`.
6. Evaluate with `MAE` and `R2`.
7. Persist model artifacts and feature-range metadata.

That consistency is useful operationally because it keeps preprocessing, metadata generation, and local inference conventions aligned across disease types.

## ONNX Conversion

The repository includes a dedicated converter in `swasthya/script.py` for taking a scikit-learn `.pkl` model and exporting it to ONNX.

Behavior of the converter:

- accepts a path to a `.pkl` model
- infers feature count from `model_metadata.json` when possible
- writes ONNX artifacts into `swasthya/onnx/` by default
- preserves a fallback `.pkl` copy if ONNX conversion fails

This utility is the bridge between model development in Python and production-style inference in Rust.

## Rust Inference Service

The Rust server lives in `swasthya/ml_inference_server` and uses:

- `axum` for HTTP routing
- `tokio` for async execution
- `serde` for request and response serialization
- `ort` for ONNX Runtime integration

### Implemented Endpoints

| Endpoint | Method | Model | Notes |
| --- | --- | --- | --- |
| `/predict/typhoid` | `POST` | `zone_encoder_typhoid.onnx` | runs inference if model is present |
| `/predict/diarrhea` | `POST` | `diarrhea_prediction_model.onnx` | normalizes input to exactly 9 features |

Expected request body:

```json
{
  "features": [1.0, 2.0, 3.0]
}
```

Expected response shape:

```json
{
  "prediction": [42.0]
}
```

### Runtime Behavior

The server loads ONNX sessions on startup from:

- `models/zone_encoder_typhoid.onnx`
- `models/diarrhea_prediction_model.onnx`

If a model is missing or cannot be loaded, the service remains online and falls back to echo-style behavior by returning the input features as the prediction. That fallback is useful for development, but it should not be treated as a production prediction path.

## Quick Start

### 1. Install Python Dependencies

From the `swasthya` directory:

```bash
pip install -e .
```

If you are not using editable installs, install the packages listed in `pyproject.toml` manually.

### 2. Train a Model

Example for dengue:

```bash
cd swasthya/dengue
python train.py
```

Example for diarrhea:

```bash
cd swasthya/diarrhea
python train.py
```

Example for typhoid:

```bash
cd swasthya/typhoid
python train.py
```

### 3. Run Local Python Inference

Examples:

```bash
cd swasthya/dengue
python use.py --sample
```

```bash
cd swasthya/diarrhea
python use.py
```

```bash
cd swasthya/typhoid
python use.py
```

### 4. Convert a Model to ONNX

Example using the repository utility:

```bash
cd swasthya
python script.py diarrhea/diarrhea_prediction_model.pkl --name diarrhea_prediction_model
```

### 5. Run the Rust Inference Server

```bash
cd swasthya/ml_inference_server
cargo run --release
```

When startup succeeds, the server binds to `http://localhost:3003`.

## Example API Calls

### Diarrhea Prediction

```bash
curl -X POST http://localhost:3003/predict/diarrhea \
  -H "Content-Type: application/json" \
  -d '{"features":[2026,11,2,1,150,30,45,60,4.7]}'
```

### Typhoid Prediction

```bash
curl -X POST http://localhost:3003/predict/typhoid \
  -H "Content-Type: application/json" \
  -d '{"features":[2026,11,5,4,250,26,45,50,3.8]}'
```

For PowerShell, use `curl.exe` instead of `curl` if alias behavior becomes a problem.

## Current Strengths

- consistent modeling pattern across disease domains
- metadata-driven clipping and safer local inference behavior
- clear separation between training and serving responsibilities
- deployable Rust service for ONNX-backed inference
- emergency-demand outputs already available for downstream use

## Current Gaps

- the root Python package entry point in `swasthya/main.py` is still a placeholder
- emergency-demand forecasting is not yet exposed as an API service
- only diarrhea and typhoid are currently wired into the Rust server
- the repository would benefit from a unified orchestration script and automated tests around API contracts

## Recommended Next Steps

1. Export the dengue model to ONNX and expose it through the Rust API.
2. Add a small FastAPI or CLI wrapper for standardized local testing across all Python models.
3. Document the schema of the emergency-demand outputs and integrate that forecast path into serving.
4. Add reproducible training commands and environment lock guidance for non-Windows users.

## Notes

This README is written as the repository landing page. The actual application code and model assets live under the `swasthya/` directory.
