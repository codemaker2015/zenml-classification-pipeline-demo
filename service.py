import typing as t
import numpy as np
import pandas as pd
import bentoml
import torch
import warnings
from model import DrugClassifier  # <-- your classifier model class

# Suppress deprecation warnings
warnings.filterwarnings("ignore", category=UserWarning)

@bentoml.service()
class DrugClassifierService:
    
    def __init__(self):
        # Add the model class to safe globals for PyTorch 2.6+
        torch.serialization.add_safe_globals([DrugClassifier])
        
        # Patch torch.load for compatibility (PyTorch >=2.6)
        original_load = torch.load
        torch.load = lambda *args, **kwargs: original_load(*args, weights_only=False, **kwargs)
        
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.model = bentoml.sklearn.load_model("drug_classifier:latest")
        except Exception as e:
            print(f"Error loading DrugClassifier: {e}")
            raise
        finally:
            torch.load = original_load
        
        print("Drug Classifier model loaded successfully!")

    @bentoml.api
    def predict(self, features: t.Dict[str, t.Any]) -> t.Dict[str, t.Any]:
        """
        Predict drug type based on input features.
        Expected input: dict with feature names as keys.
        Example:
            {
                "Age": 30,
                "Sex": "M",
                "BP": "HIGH",
                "Cholesterol": "NORMAL",
                "Na_to_K": 15.5
            }
        """
        # Convert dict to DataFrame (one row)
        features_df = pd.DataFrame([features])

        # Run prediction
        predicted_class = self.model.predict(features_df)[0]


        # Probabilities (if supported)
        probs = None
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(features_df)[0].tolist()

        return {
            "predicted_class": predicted_class,
            "probabilities": probs
        }
    
    @bentoml.api
    def health(self) -> dict:
        """Health check"""
        return {"status": "ok", "model_loaded": True}
