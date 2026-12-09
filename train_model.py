
"""
Diabetes Prediction - Machine Learning Project
Dataset: Pima Indians Diabetes Database
This educational model is not a medical diagnostic tool.
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

DATA_PATH = Path("diabetes.csv")
MODEL_PATH = Path("diabetes_model.pkl")

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]

TARGET = "Outcome"


def main():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "diabetes.csv not found. Place the dataset in the project folder."
        )

    data = pd.read_csv(DATA_PATH)

    missing = [column for column in FEATURES + [TARGET]
               if column not in data.columns]

    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    data[FEATURES] = data[FEATURES].apply(
        pd.to_numeric, errors="coerce"
    )

    data[TARGET] = pd.to_numeric(
        data[TARGET], errors="coerce"
    )

    data = data.dropna(subset=[TARGET])

    zero_missing = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI"
    ]

    for column in zero_missing:
        data[column] = data[column].replace(0, np.nan)

    X = data[FEATURES]
    y = data[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("\n========== DIABETES PREDICTION MODEL ==========")

    print(f"Training records : {len(X_train)}")
    print(f"Testing records  : {len(X_test)}")

    accuracy = accuracy_score(y_test, predictions)

    print(f"Accuracy         : {accuracy:.2%}")

    print("\nClassification Report:")

    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["No diabetes", "Diabetes"],
        zero_division=0
    ))

    print("Confusion Matrix:")

    print(confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ))

    joblib.dump(model, MODEL_PATH)

    print(f"\nModel saved successfully: {MODEL_PATH}")


if __name__ == "__main__":
    main()
