"""
train_model.py
Trains XGBoost model for customer churn prediction
"""
import os, json
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)
from xgboost import XGBClassifier

import sys
sys.path.append(os.path.dirname(__file__))
from preprocess import preprocess

MODEL_PATH  = "models/churn_model.pkl"
REPORT_PATH = "outputs/training_report.json"


def train():
    # 1. Load and preprocess
    df = preprocess("data/churn_data.csv")

    # 2. Split features and target
    X = df.drop(columns=["churned"])
    y = df["churned"]

    # 3. Train test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain : {len(X_train)} | Test : {len(X_test)}")

    # 4. Handle class imbalance
    scale = int(y_train.value_counts()[0] / y_train.value_counts()[1])

    # 5. Train XGBoost
    model = XGBClassifier(
        n_estimators      = 300,
        max_depth         = 5,
        learning_rate     = 0.05,
        subsample         = 0.8,
        colsample_bytree  = 0.8,
        scale_pos_weight  = scale,
        use_label_encoder = False,
        eval_metric       = "logloss",
        random_state      = 42,
        n_jobs            = -1
    )
    model.fit(X_train, y_train)

    # 6. Evaluate
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    roc_auc  = roc_auc_score(y_test, y_proba)
    cm       = confusion_matrix(y_test, y_pred)
    report   = classification_report(y_test, y_pred, output_dict=True)

    print(f"\nAccuracy  : {accuracy * 100:.2f}%")
    print(f"ROC-AUC   : {roc_auc * 100:.2f}%")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print(f"Confusion Matrix:")
    print(cm)

    # 7. Feature importance
    feat_imp = pd.Series(
        model.feature_importances_,
        index=X.columns
    ).sort_values(ascending=False)
    print(f"\nTop 10 Features:")
    print(feat_imp.head(10))

    # 8. Save model
    os.makedirs("models",  exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    # 9. Save report for dashboard
    summary = {
        "accuracy":           round(accuracy * 100, 2),
        "roc_auc":            round(roc_auc * 100, 2),
        "confusion_matrix":   cm.tolist(),
        "labels":             ["Retained", "Churned"],
        "report":             report,
        "feature_importance": feat_imp.head(10).to_dict(),
        "churn_rate":         round(y.mean() * 100, 2),
        "total_customers":    len(df),
    }
    with open(REPORT_PATH, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nModel saved   → {MODEL_PATH}")
    print(f"Report saved  → {REPORT_PATH}")
    return model, summary


if __name__ == "__main__":
    train()