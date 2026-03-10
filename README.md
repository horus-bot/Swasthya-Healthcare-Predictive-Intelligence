# Health & Emergency Demand Prediction System

This workspace contains a suite of predictive machine learning models and a high-performance Rust inference server. The system is designed to predict outbreak probabilities, manage healthcare emergency demand, and deploy these models efficiently using ONNX.

## 🌟 Architecture Overview

The system architecture is comprised of two main pipelines:
1. **Model Training Pipeline (Python):** Cleans data, performs exploratory data analysis (EDA), and trains models using advanced machine learning techniques (e.g., Random Forest, XGBoost) before exporting them to ONNX/Joblib formats.
2. **Inference Pipeline (Rust):** A fast and concurrent web server built with `Tokio`, `Axum`, and `ort` (ONNX Runtime) that loads the pretrained models and serves HTTP endpoints for real-time predictions.

```mermaid
graph TD
    subgraph Data & Training Ecosystem (Python)
        Data[Synthetic/Real Health Datasets] --> EDA[Jupyter Notebooks / EDA]
        EDA --> Tr[Training Scripts]
        Tr -->|Dengue| M1[(RF/XGB Dengue Model)]
        Tr -->|Diarrhea| M2[(Diarrhea ONNX Model)]
        Tr -->|Typhoid| M3[(Typhoid ONNX Model)]
        Tr -->|Emergency Demand| M4[(Emergency Forecast Pkl)]
    end

    subgraph High-Performance Inference (Rust/ONNX)
        M2 & M3 --> |Exported as ONNX| ORT[ONNX Runtime / ort]
        ORT --> Axum[Axum HTTP Server]
        Axum --> API1[POST /predict/diarrhea]
        Axum --> API2[POST /predict/typhoid]
    end

    Client[Web/Mobile Client] -->|HTTP JSON Features| Axum
    Axum -->|Prediction Response| Client
```

---

## 📂 Project Structure

### Machine Learning Models (`/ml`)

The workspace contains independent subdirectories for different predictive models. Each disease/domain has its respective dataset, data preprocessing script, and training harness.

*   🦟 **Dengue Prediction (`/ml/dengue/`)**
    *   Uses Random Forest Regressors to predict dengue incidence. Includes cross-validation, hyperparameter tuning (`RandomizedSearchCV`), and saves structured `model_metadata.json`.
*   💧 **Diarrhea Prediction (`/ml/diarrhea/`)**
    *   Predicts probable outbreak hotspots for diarrhea based on regional features. Exported optimally for the ONNX inference server.
*   🦠 **Typhoid Prediction (`/ml/typhoid/`)**
    *   Utilizes classification/regression modeling to track typhoid spread mapping out vulnerable zones based on synthetic historical datasets.
*   🚑 **Emergency Demand (`/ml/Emergency_Demand/`)**
    *   Predicts future hospital & ward emergency demands (e.g., ward-level emergency demand up to 2026). The components include Jupyter Notebooks (`Emergency_Demand_EDA.ipynb`) and pickled forecast pipelines (`ward_emergency_forecast.csv`).

### High-Performance Inference Server (`/ml/ml_inference_server/`)

To ensure real-time scalability, the backend relies on **Rust**. The server guarantees low latency, memory safety, and high throughput.

*   **Frameworks:** `Axum` (Routing), `Tokio` (Async runtime), `ort` (ONNX Runtime in Rust).
*   **Workflow:**
    *   Models are converted to `.onnx` and placed in `/ml_inference_server/models/`.
    *   The `AppState` manages `Arc<Mutex<Session>>` of ONNX runtime environments for thread-safe inference.
    *   Features are sent via `POST` as a JSON array (`{ "features": [1.1, 2.2, ...] }`), shaped into tensors, run through the `ort` session, and responded to instantly.

```mermaid
sequenceDiagram
    participant Client
    participant Axum Server
    participant ONNX Runtime
    
    Client->>Axum Server: POST /predict/{disease} {"features": [f1, f2, ...]}
    Axum Server->>Axum Server: Validate & Normalize Features
    Axum Server->>ONNX Runtime: Convert to ndarray Tensor
    ONNX Runtime->>ONNX Runtime: Model Inference
    ONNX Runtime-->>Axum Server: Extract Output Tensor(s)
    Axum Server-->>Client: 200 OK {"prediction": [p1]}
```

---

## 🚀 Getting Started

### 1. Training the Models (Python)
Ensure you have `pandas`, `scikit-learn`, `onnx`, `onnxmltools` (or equivalent) installed.
```bash
cd ml/dengue
python train.py
```
*(Repeat for `/diarrhea`, `/typhoid`, etc. depending on which models you need to recreate).*

### 2. Running the Inference Server (Rust)
Ensure you have the Rust toolchain installed.
```bash
cd ml/ml_inference_server
cargo build --release
cargo run --release
```
The server will bind to a dedicated port and output `Loading model from...` once the ONNX sessions are successfully established.
