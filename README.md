# ZenML Drug Classifier

A production-ready machine learning pipeline for drug classification using **ZenML**, **MLflow**, and **BentoML**. This project demonstrates modern MLOps best practices for orchestrating, tracking, and deploying machine learning models.

## Project Overview

This repository implements an end-to-end ML system that:
- **Orchestrates** ML workflows using [ZenML](https://zenml.io/)
- **Tracks experiments** with [MLflow](https://mlflow.org/)
- **Deploys models** via [BentoML](https://www.bentoml.com/) services
- Classifies drugs based on patient characteristics
- Provides cross-validation, performance testing, and model versioning

### Use Case

Predicts drug type (classification) based on patient features:
- **Age**: Patient age
- **Sex**: Gender (M/F)
- **Blood Pressure (BP)**: Blood pressure level (LOW/NORMAL/HIGH)
- **Cholesterol**: Cholesterol level (NORMAL/HIGH)
- **Na_to_K**: Sodium-to-Potassium ratio

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   ZenML Pipeline Orchestration              │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Load Data → Cross-Validate → Train → Test → Save Model   │
│                      ↓          ↓       ↓        ↓         │
│                    MLflow Experiment Tracking               │
│                                                             │
└─────────────────────────────────────────────────────────────┘
                              ↓
                    BentoML Model Registry
                              ↓
                   REST API Service (localhost:3000)
```

## 📁 Project Structure

```
zenml_classifier/
├── README.md                 # This file
├── pyproject.toml           # Project configuration & dependencies
├── requirements.txt         # Python package dependencies
│
├── pipeline.py              # Main ZenML orchestration pipeline
├── train.py                 # Standalone training script
├── model.py                 # DrugClassifier ML model implementation
├── service.py               # BentoML service for model serving
├── main.py                  # Entry point
│
├── test_client.py           # Client for testing the BentoML service
├── data/
│   └── drug200.csv         # Training dataset (200 samples)
│
└── mlruns/                  # MLflow experiment tracking directory
    └── 0/                   # Experiment runs and artifacts
```

## 🔧 Installation

### Prerequisites
- Python 3.13+
- pip or conda package manager

### Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd zenml_classifier
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   
   Or using pyproject.toml:
   ```bash
   pip install -e .
   ```

## 📦 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| **pandas** | ≥2.3.2 | Data manipulation and analysis |
| **scikit-learn** | ≥1.7.1 | Machine learning algorithms and preprocessing |
| **joblib** | ≥1.5.1 | Model serialization |
| **mlflow** | ≥3.3.1 | Experiment tracking and model registry |
| **zenml** | ≥0.84.2 | ML pipeline orchestration |
| **bentoml** | ≥1.4.21 | Model serving and deployment |
| **torch** | ≥2.8.0 | Deep learning framework (for compatibility) |
| **requests** | ≥2.32.5 | HTTP client for API testing |

## 🚀 Quick Start

### 1. Run the Training Pipeline

Execute the ZenML pipeline with multiple configurations:

```bash
python pipeline.py
```

This will:
- Load the drug dataset
- Perform k-fold cross-validation (default: 5 folds)
- Train a Random Forest classifier
- Evaluate model performance on test set
- Save the trained model to BentoML registry
- Log all metrics and parameters to MLflow

**Expected Output:**
```
Running Drug Classification Pipeline 1 with config: {...}
Running Drug Classification Pipeline 2 with config: {...}

To inspect experiment runs, start MLflow UI with:
    mlflow ui --backend-store-uri sqlite:///mlruns/0/meta.yaml
```

### 2. Inspect Experiment Runs

View all training runs and metrics using MLflow UI:

```bash
mlflow ui
```

Navigate to `http://localhost:5000` in your browser to explore:
- Experiment metrics (accuracy, cross-validation scores)
- Model parameters (test_size, random_state, cv_folds)
- Training artifacts

### 3. Serve the Model with BentoML

Start the BentoML service API:

```bash
bentoml serve service:DrugClassifierService --reload
```

The service will be available at `http://localhost:3000`

### 4. Test the API

Run the client script to make predictions:

```bash
python test_client.py
```

**Request Format:**
```python
{
    "Age": 30,
    "Sex": "M",
    "BP": "HIGH",
    "Cholesterol": "NORMAL",
    "Na_to_K": 15.5
}
```

**Response:**
```json
{
    "predicted_class": "drugY",
    "probabilities": [0.15, 0.72, 0.13]
}
```

## 📊 Model Details

### DrugClassifier Architecture

The model implements a scikit-learn pipeline with:

1. **Preprocessing (ColumnTransformer)**
   - One-Hot Encoding for categorical features: Sex, BP, Cholesterol
   - Pass-through for numeric features: Age, Na_to_K

2. **Classification (RandomForestClassifier)**
   - 100 decision trees
   - Random state: 42 (for reproducibility)

```python
Pipeline(
    steps=[
        ("preprocessor", ColumnTransformer(...)),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
    ]
)
```

### Model Performance Metrics

- **Training**: Accuracy, cross-validation scores
- **Testing**: Accuracy, classification report
- **All metrics logged to MLflow**

## 🔄 Pipeline Workflow

The ZenML pipeline (`pipeline.py`) consists of these steps:

| Step | Input | Output | Purpose |
|------|-------|--------|---------|
| `load_dataset()` | - | DataFrame | Load drug200.csv |
| `cross_validate_dataset()` | DataFrame, Config | CV metrics | K-fold cross-validation |
| `train_model()` | DataFrame, Config | DrugClassifier | Train model on train set |
| `test_model_performance()` | Model, DataFrame | Test metrics | Evaluate on test set |
| `save_model()` | CV results, Test results, Model | - | Save to BentoML registry |

## 🛠️ Configuration

### TrainerConfig

Modify training parameters in `pipeline.py`:

```python
class TrainerConfig(BaseModel):
    test_size: float = 0.2          # Train/test split ratio
    random_state: int = 42          # Random seed for reproducibility
    cv_folds: int = 5               # Number of cross-validation folds
```

### Running Multiple Configurations

The pipeline supports running with different hyperparameters:

```python
configs = [
    {"test_size": 0.2, "random_state": 42, "cv_folds": 5},
    {"test_size": 0.3, "random_state": 1, "cv_folds": 3},
]
```

## 📝 API Endpoints

### Predict Endpoint
- **URL**: `POST /predict`
- **Content-Type**: `application/json`
- **Request Body**:
  ```json
  {
    "features": {
      "Age": 30,
      "Sex": "M",
      "BP": "HIGH",
      "Cholesterol": "NORMAL",
      "Na_to_K": 15.5
    }
  }
  ```
- **Response**:
  ```json
  {
    "predicted_class": "drugY",
    "probabilities": [0.15, 0.72, 0.13]
  }
  ```

### Health Check Endpoint
- **URL**: `GET /health`
- **Response**: `{"status": "ok", "model_loaded": true}`

## 📂 Data

### Dataset: drug200.csv
- **Records**: 200 samples
- **Features**: 5 predictive features + 1 target
- **Target Classes**: Drug types (e.g., drugA, drugB, drugC, drugX, drugY)
- **Format**: CSV with headers

**Sample Record:**
```csv
Age,Sex,BP,Cholesterol,Na_to_K,Drug
30,M,HIGH,NORMAL,15.5,drugY
```

## 🔍 Development Workflow

### Train Locally
```bash
# Single training run with logging
python train.py
```

### Orchestrate with ZenML
```bash
# Full pipeline orchestration with MLflow integration
python pipeline.py
```

### Serve Model
```bash
# Start API service
bentoml serve service:DrugClassifierService --reload
```

### Test Service
```bash
# Send test requests
python test_client.py
```

## 📈 Monitoring & Tracking

### MLflow Dashboard

View all experiment runs and metrics:
```bash
mlflow ui --backend-store-uri sqlite:///mlruns
```

Tracks:
- ✅ Cross-validation accuracy
- ✅ Test accuracy
- ✅ Training parameters
- ✅ Model artifacts

### ZenML Stack

Check active ZenML stack:
```bash
zenml stack list
zenml stack describe
```

## 🚨 Troubleshooting

### Issue: Model not found in BentoML
**Solution**: Ensure pipeline.py has been run successfully to save the model
```bash
python pipeline.py
bentoml models list  # Check if drug_classifier exists
```

### Issue: MLflow UI not connecting
**Solution**: Verify the backend store URI matches
```bash
mlflow ui --backend-store-uri sqlite:///mlruns
```

### Issue: PyTorch compatibility warnings
**Solution**: These are suppressed in the code, but if issues persist:
```bash
pip install --upgrade torch
```

## 📚 Resources

- [ZenML Documentation](https://docs.zenml.io/)
- [MLflow Documentation](https://mlflow.org/docs/)
- [BentoML Documentation](https://docs.bentoml.com/)
- [scikit-learn Documentation](https://scikit-learn.org/)

## 🤝 Contributing

Contributions welcome! For bug reports or feature requests, please open an issue.

## 🎯 Future Enhancements

- [ ] Add hyperparameter tuning (GridSearchCV, Optuna)
- [ ] Implement data validation with Pandera
- [ ] Add model explainability (SHAP, LIME)
- [ ] Deploy to cloud platforms (AWS, GCP, Azure)
- [ ] Implement automated retraining pipeline
- [ ] Add comprehensive unit tests
- [ ] Create Docker containerization
- [ ] Implement feature engineering steps