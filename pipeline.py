import bentoml
import mlflow
import pandas as pd
from zenml.pipelines import pipeline
from zenml.steps import step
from zenml.client import Client
from pydantic import BaseModel
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score
from model import DrugClassifier


class TrainerConfig(BaseModel):
    """Trainer parameters"""
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 5


# --- Steps ---
@step
def load_dataset() -> pd.DataFrame:
    return pd.read_csv("data/drug200.csv")


@step
def cross_validate_dataset(config: TrainerConfig, data: pd.DataFrame) -> dict:
    X = data.drop("Drug", axis=1)
    y = data["Drug"]

    model = DrugClassifier().model

    # Start a new MLflow run
    with mlflow.start_run(nested=True):
        scores = cross_val_score(model, X, y, cv=config.cv_folds)
        mlflow.log_metric("cv_mean_acc", scores.mean())
        return {"cv_mean_acc": scores.mean(), "cv_scores": scores.tolist()}


@step
def train_model(config: TrainerConfig, data: pd.DataFrame) -> DrugClassifier:
    X = data.drop("Drug", axis=1)
    y = data["Drug"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.test_size, random_state=config.random_state
    )

    classifier = DrugClassifier()
    classifier.fit(X_train, y_train)

    with mlflow.start_run(nested=True):
        mlflow.log_param("test_size", config.test_size)
        mlflow.log_param("random_state", config.random_state)

    return classifier


@step
def test_model_performance(model: DrugClassifier, data: pd.DataFrame) -> dict:
    X = data.drop("Drug", axis=1)
    y = data["Drug"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    with mlflow.start_run(nested=True):
        mlflow.log_metric("test_accuracy", acc)

    return {"accuracy": acc}


@step
def save_model(cv_results: dict, test_results: dict, model: DrugClassifier) -> None:
    metadata = {
        "accuracy": test_results["accuracy"],
        "cv_stats": cv_results,
    }

    model_name = "drug_classifier"
    bentoml.sklearn.save_model(
        model_name,
        model.model,   # sklearn model inside our wrapper
        metadata=metadata,
    )


# --- Pipeline ---
@pipeline(enable_cache=False)
def drug_classification_pipeline(config: TrainerConfig) -> None:
    """
    Drug Classification Pipeline
    """
    data = load_dataset()
    cv_results = cross_validate_dataset(config=config, data=data)
    model = train_model(config=config, data=data)
    test_results = test_model_performance(model=model, data=data)
    save_model(cv_results=cv_results, test_results=test_results, model=model)


if __name__ == "__main__":
    configs = [
        {"test_size": 0.2, "random_state": 42, "cv_folds": 5},
        {"test_size": 0.3, "random_state": 1, "cv_folds": 3},
    ]

    for i, config_dict in enumerate(configs):
        print(f"Running Drug Classification Pipeline {i+1} with config: {config_dict}")
        with mlflow.start_run(run_name=f"drug_pipeline_run_{i+1}"):
            config = TrainerConfig(**config_dict)
            mlflow.log_params(config_dict)
            pipeline_run = drug_classification_pipeline(config=config)

    # Show MLflow tracking info
    client = Client()
    stack = client.active_stack
    if stack.experiment_tracker:
        print(
            f"\nTo inspect experiment runs, start MLflow UI with:\n"
            f"    mlflow ui --backend-store-uri {stack.experiment_tracker.get_tracking_uri()}\n"
        )
    else:
        print("\nNo MLflow experiment tracker configured in the active ZenML stack.\n")
