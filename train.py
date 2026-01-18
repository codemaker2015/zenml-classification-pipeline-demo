import pandas as pd
from model import DrugClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import mlflow

# Load dataset
data = pd.read_csv("data/drug200.csv")

X = data.drop("Drug", axis=1)
y = data["Drug"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize classifier
classifier = DrugClassifier()

# MLflow tracking
mlflow.set_experiment("drug_classification")

with mlflow.start_run():
    classifier.fit(X_train, y_train)
    y_pred = classifier.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {acc}")
    print(classification_report(y_test, y_pred))

    mlflow.log_metric("accuracy", acc)

    classifier.save("drug_classifier.pkl")
    mlflow.log_artifact("drug_classifier.pkl")
