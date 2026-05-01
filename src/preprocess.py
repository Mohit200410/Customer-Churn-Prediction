"""
preprocess.py
Cleans and engineers features from raw churn dataset
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

def add_features(df):
    df = df.copy()

    # Engagement rate (how active out of 30 days)
    df["engagement_rate"] = (df["active_days"] / 30.0).clip(0, 1)

    # Usage per login session
    df["usage_per_login"] = (
        df["monthly_usage_hours"] / (df["login_count"] + 1e-3)
    )

    # Support intensity (SLA breaches weighted more)
    df["support_intensity"] = (
        df["support_tickets"] + 3 * df["sla_breaches"]
    )

    # Email click through rate
    df["email_ctr"] = (
        df["email_clicks"] / (df["email_opens"] + 1e-3)
    )

    # Price sensitivity (billing vs tenure)
    df["price_to_tenure"] = (
        df["billing_amount"] / (df["tenure_months"] + 1e-3)
    )

    return df


def encode_features(df):
    df = df.copy()

    # Label encode categorical columns
    le = LabelEncoder()
    df["plan_tier"] = le.fit_transform(df["plan_tier"])
    df["region"]    = le.fit_transform(df["region"])

    # Convert booleans to integers
    df["is_autopay"]       = df["is_autopay"].astype(int)
    df["is_discounted"]    = df["is_discounted"].astype(int)
    df["has_family_bundle"]= df["has_family_bundle"].astype(int)

    return df


def preprocess(path="data/churn_data.csv"):
    df = pd.read_csv(path)

    print(f"Raw data shape   : {df.shape}")
    print(f"Missing values   : {df.isnull().sum().sum()}")
    print(f"Churn rate       : {df['churned'].mean()*100:.1f}%")

    # Drop ID column
    df = df.drop(columns=["customer_id"])

    # Add engineered features
    df = add_features(df)

    # Encode categorical features
    df = encode_features(df)

    print(f"Processed shape  : {df.shape}")
    print(f"Features created : engagement_rate, usage_per_login,")
    print(f"                   support_intensity, email_ctr, price_to_tenure")

    return df


if __name__ == "__main__":
    df = preprocess()
    print(df.head())
    print(df.dtypes)