import pickle
import pandas as pd


class ClassicalClassifier:
    """
    Klasa odpowiedzialna za obsługę klasycznych modeli
    klasyfikacyjnych zapisanych w plikach pickle.
    """

    def __init__(self, model_path: str):
        self.model_path = model_path
        self.payload = self._load_model()
        self.model = self.payload["model"]
        self.feature_names = self.payload["feature_names"]
        self.labels = self.payload.get("labels", [])

    def _load_model(self):
        with open(self.model_path, "rb") as f:
            return pickle.load(f)

    def _prepare_input(self, features: dict) -> pd.DataFrame:
        row = {
            name: float(features[name])
            for name in self.feature_names
        }

        return pd.DataFrame(
            [row],
            columns=self.feature_names
        )

    def predict(self, features: dict):
        X = self._prepare_input(features)
        return self.model.predict(X)[0]

    def predict_proba(self, features: dict) -> dict:
        X = self._prepare_input(features)

        if not hasattr(self.model, "predict_proba"):
            return {}

        probabilities = self.model.predict_proba(X)[0]

        return {
            class_name: float(probability)
            for class_name, probability
            in zip(self.model.classes_, probabilities)
        }


# =========================================================
# Funkcje zachowane dla zgodności z istniejącym kodem
# =========================================================

def load_model(model_path: str):
    with open(model_path, "rb") as f:
        return pickle.load(f)


def classify(features: dict, model_payload: dict):
    model = model_payload["model"]
    feature_names = model_payload["feature_names"]

    row = {
        name: float(features[name])
        for name in feature_names
    }

    X = pd.DataFrame(
        [row],
        columns=feature_names
    )

    return model.predict(X)[0]