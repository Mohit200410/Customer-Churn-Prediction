"""
generate_dataset.py
Creates synthetic customer churn dataset
"""
import pandas as pd
import numpy as np
import os

np.random.seed(42)

def generate_dataset(n=1000, save_path="data/churn_data.csv"):

    # Customer features
    tenure          = np.random.randint(1, 72, n)
    billing_amount  = np.round(np.random.uniform(200, 5000, n), 2)
    monthly_usage   = np.round(np.random.uniform(1, 200, n), 2)
    active_days     = np.random.randint(1, 30, n)
    login_count     = np.random.randint(1, 100, n)
    support_tickets = np.random.randint(0, 10, n)
    sla_breaches    = np.random.randint(0, 5, n)
    nps_score       = np.random.randint(1, 10, n)
    email_opens     = np.random.randint(0, 50, n)
    email_clicks    = np.random.randint(0, 20, n)
    device_count    = np.random.randint(1, 5, n)
    add_on_count    = np.random.randint(0, 5, n)
    promotions      = np.random.randint(0, 5, n)
    last_payment    = np.random.randint(1, 60, n)
    last_campaign   = np.random.randint(1, 90, n)
    avg_session     = np.round(np.random.uniform(5, 120, n), 2)

    plan_tier       = np.random.choice(["Basic", "Standard", "Premium"], n)
    region          = np.random.choice(["North", "South", "East", "West"], n)
    is_autopay      = np.random.choice([True, False], n)
    is_discounted   = np.random.choice([True, False], n)
    has_family      = np.random.choice([True, False], n)

    # Churn logic — business rules
    churn_score = (
        (tenure < 12).astype(int) * 2 +
        (billing_amount > 3000).astype(int) * 2 +
        (active_days < 10).astype(int) * 2 +
        (support_tickets > 5).astype(int) * 2 +
        (nps_score < 4).astype(int) * 2 +
        (last_payment > 30).astype(int) * 1 +
        (~is_autopay).astype(int) * 1 +
        (sla_breaches > 2).astype(int) * 1 +
        (monthly_usage < 20).astype(int) * 1 +
        (login_count < 10).astype(int) * 1
    )

    # Add noise
    churn_score = churn_score + np.random.randint(0, 3, n)
    churned = (churn_score >= 7).astype(int)

    df = pd.DataFrame({
        "customer_id":          [f"CUST{str(i).zfill(4)}" for i in range(n)],
        "tenure_months":        tenure,
        "billing_amount":       billing_amount,
        "monthly_usage_hours":  monthly_usage,
        "active_days":          active_days,
        "login_count":          login_count,
        "support_tickets":      support_tickets,
        "sla_breaches":         sla_breaches,
        "nps_score":            nps_score,
        "email_opens":          email_opens,
        "email_clicks":         email_clicks,
        "device_count":         device_count,
        "add_on_count":         add_on_count,
        "promotions_redeemed":  promotions,
        "last_payment_days_ago":last_payment,
        "last_campaign_days_ago":last_campaign,
        "avg_session_min":      avg_session,
        "plan_tier":            plan_tier,
        "region":               region,
        "is_autopay":           is_autopay,
        "is_discounted":        is_discounted,
        "has_family_bundle":    has_family,
        "churned":              churned,
    })

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"Dataset saved → {save_path}")
    print(f"Total customers : {n}")
    print(f"Churned         : {churned.sum()} ({churned.mean()*100:.1f}%)")
    print(f"Retained        : {n - churned.sum()} ({(1-churned.mean())*100:.1f}%)")
    return df

if __name__ == "__main__":
    generate_dataset()