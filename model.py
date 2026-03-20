"""
model.py — EcoNudge Pro
ML engine: Decision Tree Classifier for CO₂ impact prediction.
"""

import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ── Encodings ──────────────────────────────────────────────────────────────
TRANSPORT_MAP = {"bicycle": 0, "electric": 1, "public": 2, "car": 3, "flight": 4}
FOOD_MAP      = {"vegan": 0, "vegetarian": 1, "pescatarian": 2, "omnivore": 3, "meat_heavy": 4}
SHOPPING_MAP  = {"minimal": 0, "moderate": 1, "frequent": 2, "heavy": 3}
IMPACT_MAP    = {"Low": 0, "Medium": 1, "High": 2}
IMPACT_REV    = {0: "Low", 1: "Medium", 2: "High"}


def load_and_train(data_path="data.csv"):
    """Load dataset, train Decision Tree, return (model, accuracy)."""
    df = pd.read_csv(data_path)
    df["transport_enc"] = df["transport"].map(TRANSPORT_MAP)
    df["food_enc"]      = df["food"].map(FOOD_MAP)
    df["shopping_enc"]  = df["shopping"].map(SHOPPING_MAP)
    df["impact_enc"]    = df["impact_level"].map(IMPACT_MAP)

    X = df[["transport_enc", "food_enc", "electricity", "shopping_enc", "distance"]].values
    y = df["impact_enc"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = DecisionTreeClassifier(max_depth=6, min_samples_split=4,
                                   min_samples_leaf=2, random_state=42)
    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))
    return model, accuracy


def predict_impact(model, transport, food, shopping, electricity, distance):
    """Return (impact_level_str, proba_array)."""
    features = [[
        TRANSPORT_MAP.get(transport, 3),
        FOOD_MAP.get(food, 3),
        float(electricity),
        SHOPPING_MAP.get(shopping, 1),
        float(distance),
    ]]
    pred  = model.predict(features)[0]
    proba = model.predict_proba(features)[0]
    return IMPACT_REV[pred], proba


def get_feature_importance(model):
    names = ["Transport", "Food & Diet", "Electricity", "Shopping", "Distance"]
    return dict(zip(names, model.feature_importances_))
