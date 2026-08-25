import os
import json
import pandas as pd
import pickle

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

# ===== ŚCIEŻKI =====
DATA_PATH = "data/features.csv"
MODELS_DIR = "models"
REPORTS_DIR = "reports"

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# ===== WCZYTANIE DANYCH =====
df = pd.read_csv(DATA_PATH)

if "label" not in df.columns:
    raise ValueError("Brak kolumny 'label' w features.csv")

# y = etykiety
y = df["label"]

# X = TYLKO cechy numeryczne
X = (
    df.drop(columns=["label"], errors="ignore")
      .select_dtypes(include=["number"])
)

if X.empty:
    raise ValueError("Brak kolumn numerycznych do trenowania modelu")

feature_names = list(X.columns)

print("Używane cechy:", feature_names)

# ===== PODZIAŁ NA ZBIORY =====
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ===== MODELE =====
models = {
    "random_forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),
    "gradient_boosting": GradientBoostingClassifier(
        random_state=42
    ),
}

summary = {}

# ===== TRENING + EWALUACJA =====
for name, model in models.items():
    print(f"\n=== Trenowanie modelu: {name} ===")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    #Metryki
    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    print("Accuracy:", acc)
    print("Precision (weighted):", precision)
    print("Recall (weighted):", recall)
    print("F1-score (weighted):", f1)

    # ----- RAPORT KLASYFIKACJI -----
    report_text = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    report_path = os.path.join(REPORTS_DIR, f"{name}_classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    # ----- MACIERZ POMYŁEK -----
    labels_sorted = sorted(y.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)

    cm_df = pd.DataFrame(
        cm,
        index=labels_sorted,
        columns=labels_sorted
    )

    cm_path = os.path.join(REPORTS_DIR, f"{name}_confusion_matrix.csv")
    cm_df.to_csv(cm_path, index=True)

    # ----- ZAPIS MODELU -----
    payload = {
        "model": model,
        "feature_names": feature_names,
        "labels": labels_sorted
    }

    model_path = os.path.join(MODELS_DIR, f"{name}.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(payload, f)

    summary[name] = {
        "accuracy": acc,
        "precision_weighted": precision,
        "recall_weighted": recall,
        "f1_weighted": f1,
        "files": {
            "model": model_path,
            "classification_report": report_path,
            "confusion_matrix": cm_path,
        }
    }

# ===== ZAPIS PODSUMOWANIA =====
summary_path = os.path.join(REPORTS_DIR, "summary_metrics.json")
with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

print("\n Trening zakończony poprawnie.")
print("Modele zapisane w:", MODELS_DIR)
print("Raporty zapisane w:", REPORTS_DIR)
