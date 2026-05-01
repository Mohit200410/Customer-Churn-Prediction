"""
dashboard.py
Customer Churn Prediction Dashboard
Run: streamlit run app/dashboard.py
"""
import os, sys, json
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT, "src"))
from preprocess import add_features, encode_features

MODEL_PATH  = os.path.join(ROOT, "models", "churn_model.pkl")
REPORT_PATH = os.path.join(ROOT, "outputs", "training_report.json")

st.set_page_config(
    page_title="Churn Prediction Dashboard",
    page_icon="📉",
    layout="wide"
)

# ── Theme ─────────────────────────────────────────────────────────────────────
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True

D = st.session_state.dark_mode

BG       = "#0f1117"     if D else "#f4f6fb"
CARD     = "#1e2130"     if D else "#ffffff"
CARD2    = "#2a2d3e"     if D else "#eef1f8"
BORDER   = "#2e3250"     if D else "#d0d7e8"
TEXT     = "#ffffff"     if D else "#1a1a2e"
SUBTEXT  = "#8892b0"     if D else "#555e7a"
ACCENT   = "#00d4ff"     if D else "#0066cc"
PLOTBG   = "#0f1117"     if D else "#f4f6fb"
BTNGRAD  = "linear-gradient(135deg,#00d4ff,#0099cc)" if D else "linear-gradient(135deg,#0066cc,#004499)"
TOGGLE   = "☀️ Light Mode" if D else "🌙 Dark Mode"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');
html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
    background-color: {BG} !important;
    color: {TEXT} !important;
}}
.main {{ background-color: {BG} !important; }}
.block-container {{ padding: 2rem 3rem; }}
h1 {{ color: {ACCENT}; font-size: 2.3rem; font-weight: 800; }}
h2, h3 {{ color: {TEXT}; }}
.card {{
    background: linear-gradient(135deg, {CARD}, {CARD2});
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    border: 1px solid {BORDER};
    margin-bottom: 1rem;
    transition: transform 0.2s;
}}
.card:hover {{ transform: translateY(-4px); }}
.card-value {{ font-size: 2rem; font-weight: 800; }}
.card-label {{ font-size: 0.85rem; color: {SUBTEXT}; margin-top: 0.3rem; }}
.result-box {{
    background: {CARD};
    border-radius: 12px;
    padding: 1.5rem;
    margin-top: 1rem;
    border-left: 5px solid {ACCENT};
    font-size: 1.2rem;
    font-weight: 700;
    color: {TEXT};
}}
section[data-testid="stSidebar"] {{
    background-color: {CARD} !important;
    border-right: 1px solid {BORDER};
}}
section[data-testid="stSidebar"] * {{ color: {TEXT} !important; }}
.stButton > button {{
    background: {BTNGRAD};
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 2rem;
    font-weight: 700;
    font-size: 1rem;
    transition: all 0.2s;
}}
.stButton > button:hover {{
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(0,150,255,0.3);
}}
.stTextInput input, .stNumberInput input, .stSelectbox div {{
    background-color: {CARD} !important;
    color: {TEXT} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 8px !important;
}}
</style>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_report():
    with open(REPORT_PATH) as f:
        return json.load(f)

def predict_single(data: dict, model):
    df = pd.DataFrame([data])
    df = add_features(df)
    df = encode_features(df)

    # Fix column order to match training
    expected_cols = model.get_booster().feature_names
    for col in expected_cols:
        if col not in df.columns:
            df[col] = 0
    df = df[expected_cols]

    prob  = model.predict_proba(df)[0][1]
    label = model.predict(df)[0]
    return prob, label

def get_risk(prob):
    if prob >= 0.7:
        return "🔴 HIGH RISK",   "#ff4b6e"
    elif prob >= 0.4:
        return "🟡 MEDIUM RISK", "#f0a500"
    else:
        return "🟢 LOW RISK",    "#00cc66"

def get_action(prob, data):
    if prob >= 0.7:
        if data["support_tickets"] > 5:
            return "📞 Priority Support Call + Apology Credit"
        elif data["tenure_months"] < 12:
            return "🎁 Onboarding Coach + Welcome Bonus"
        else:
            return "💰 Retention Discount + Plan Downgrade Option"
    elif prob >= 0.4:
        if not data["is_autopay"]:
            return "🔔 AutoPay Setup Incentive"
        else:
            return "📧 Re-engagement Email Campaign"
    else:
        return "✅ No Action Needed — Customer is Stable"

# ── Header ────────────────────────────────────────────────────────────────────
col_title, col_toggle = st.columns([6, 1])
with col_title:
    st.markdown("# 📉 Customer Churn Prediction Dashboard")
    st.markdown(f"<span style='color:{SUBTEXT}'>Predict which customers are likely to leave — and act before they do</span>",
                unsafe_allow_html=True)
with col_toggle:
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button(TOGGLE):
        st.session_state.dark_mode = not st.session_state.dark_mode
        st.rerun()

st.markdown("---")

try:
    model  = load_model()
    report = load_report()
    loaded = True
except:
    loaded = False
    st.error("❌ Model not found! Run: python src/train_model.py")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Navigation")
    page = st.radio("Go to", [
        "🏠 Overview",
        "🔍 Predict Single Customer",
        "📂 Bulk CSV Prediction",
        "📊 Model Performance"
    ])
    st.markdown("---")
    if loaded:
        st.success(f"✅ Accuracy : {report['accuracy']}%")
        st.success(f"✅ ROC-AUC  : {report['roc_auc']}%")
    st.markdown("---")
    st.markdown(f"""
    <span style='color:{SUBTEXT}'>
    Built with:<br>
    🔹 XGBoost Classifier<br>
    🔹 Feature Engineering<br>
    🔹 Streamlit + Plotly<br>
    🔹 Dark / Light Mode
    </span>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Overview
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview" and loaded:
    st.markdown("## 🏠 Project Overview")

    c1, c2, c3, c4 = st.columns(4)
    metrics = [
        ("Total Customers",  report["total_customers"], ACCENT,    "👥"),
        ("Churn Rate",       f"{report['churn_rate']}%", "#ff4b6e", "📉"),
        ("Model Accuracy",   f"{report['accuracy']}%",  "#00cc66", "🎯"),
        ("ROC-AUC Score",    f"{report['roc_auc']}%",   "#f0a500", "📈"),
    ]
    for col, (label, value, color, icon) in zip([c1,c2,c3,c4], metrics):
        with col:
            st.markdown(f"""
            <div class="card">
                <div class="card-value" style="color:{color}">{icon} {value}</div>
                <div class="card-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🔑 Top Churn Drivers")
        feat_imp = report["feature_importance"]
        fig = go.Figure(go.Bar(
            x=list(feat_imp.values()),
            y=list(feat_imp.keys()),
            orientation="h",
            marker_color=ACCENT,
        ))
        fig.update_layout(
            paper_bgcolor=PLOTBG, plot_bgcolor=PLOTBG,
            font_color=TEXT, height=400,
            xaxis_title="Importance Score",
            yaxis=dict(autorange="reversed")
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### 📊 Churn vs Retained")
        churn_rate    = report["churn_rate"]
        retained_rate = round(100 - churn_rate, 2)
        fig2 = go.Figure(go.Pie(
            labels=["Retained", "Churned"],
            values=[retained_rate, churn_rate],
            hole=0.5,
            marker_colors=["#00cc66", "#ff4b6e"]
        ))
        fig2.update_layout(
            paper_bgcolor=PLOTBG,
            font_color=TEXT,
            height=400
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    st.markdown("### 💡 Retention Actions Guide")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""
        <div class="card">
            <div class="card-value" style="color:#ff4b6e">🔴 High Risk</div>
            <div class="card-label" style="margin-top:0.8rem">
                • Retention discount<br>
                • Priority support call<br>
                • Plan downgrade option<br>
                • Onboarding coach
            </div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="card">
            <div class="card-value" style="color:#f0a500">🟡 Medium Risk</div>
            <div class="card-label" style="margin-top:0.8rem">
                • AutoPay incentive<br>
                • Re-engagement email<br>
                • Feature tips<br>
                • Loyalty rewards
            </div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="card">
            <div class="card-value" style="color:#00cc66">🟢 Low Risk</div>
            <div class="card-label" style="margin-top:0.8rem">
                • No action needed<br>
                • Upsell opportunity<br>
                • Referral program<br>
                • Premium upgrade
            </div>
        </div>
        """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Predict Single Customer
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Predict Single Customer" and loaded:
    st.markdown("## 🔍 Predict Single Customer")
    st.markdown("Fill in the customer details below:")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### 📋 Basic Info")
        tenure         = st.number_input("Tenure (months)",          0, 100, 12)
        billing        = st.number_input("Billing Amount (₹)",       0, 10000, 1500)
        plan_tier      = st.selectbox("Plan Tier", ["Basic", "Standard", "Premium"])
        region         = st.selectbox("Region",    ["North", "South", "East", "West"])

    with col2:
        st.markdown("#### 📱 Usage Info")
        usage          = st.number_input("Monthly Usage (hours)",     0, 500, 50)
        active_days    = st.number_input("Active Days (last month)",  0, 30,  15)
        login_count    = st.number_input("Login Count",               0, 200, 20)
        avg_session    = st.number_input("Avg Session (min)",         0, 300, 30)
        device_count   = st.number_input("Device Count",              1, 10,  2)

    with col3:
        st.markdown("#### 🎯 Engagement Info")
        support        = st.number_input("Support Tickets",           0, 20,  1)
        sla            = st.number_input("SLA Breaches",              0, 10,  0)
        nps            = st.number_input("NPS Score (1-10)",          1, 10,  7)
        email_opens    = st.number_input("Email Opens",               0, 100, 10)
        email_clicks   = st.number_input("Email Clicks",              0, 50,  3)
        add_ons        = st.number_input("Add-On Count",              0, 10,  1)
        promotions     = st.number_input("Promotions Redeemed",       0, 10,  1)
        last_payment   = st.number_input("Last Payment (days ago)",   0, 90,  10)
        last_campaign  = st.number_input("Last Campaign (days ago)",  0, 180, 30)
        is_autopay     = st.checkbox("AutoPay Enabled",   value=True)
        is_discounted  = st.checkbox("Is Discounted",     value=False)
        has_family     = st.checkbox("Has Family Bundle", value=False)

    if st.button("🚀 Predict Churn"):
        data = {
            "tenure_months":         tenure,
            "billing_amount":        billing,
            "monthly_usage_hours":   usage,
            "active_days":           active_days,
            "login_count":           login_count,
            "avg_session_min":       avg_session,
            "device_count":          device_count,
            "add_on_count":          add_ons,
            "support_tickets":       support,
            "sla_breaches":          sla,
            "nps_score":             nps,
            "email_opens":           email_opens,
            "email_clicks":          email_clicks,
            "promotions_redeemed":   promotions,
            "last_payment_days_ago": last_payment,
            "last_campaign_days_ago":last_campaign,
            "plan_tier":             plan_tier,
            "region":                region,
            "is_autopay":            is_autopay,
            "is_discounted":         is_discounted,
            "has_family_bundle":     has_family,
        }

        prob, label = predict_single(data, model)
        risk, color = get_risk(prob)
        action      = get_action(prob, data)

        st.markdown(f"""
        <div class="result-box">
            Churn Probability : <span style="color:{color}">{prob*100:.1f}%</span><br>
            Risk Level        : <span style="color:{color}">{risk}</span><br>
            Recommended Action: <span style="color:{ACCENT}">{action}</span>
        </div>
        """, unsafe_allow_html=True)

        # Gauge chart
        fig = go.Figure(go.Indicator(
            mode  = "gauge+number",
            value = round(prob * 100, 1),
            title = {"text": "Churn Probability %", "font": {"color": TEXT}},
            gauge = {
                "axis": {"range": [0, 100]},
                "bar":  {"color": color},
                "steps": [
                    {"range": [0,  40],  "color": "#1a3a1a"},
                    {"range": [40, 70],  "color": "#3a3010"},
                    {"range": [70, 100], "color": "#3a1020"},
                ],
                "threshold": {
                    "line":  {"color": "white", "width": 4},
                    "thickness": 0.75,
                    "value": 70
                }
            }
        ))
        fig.update_layout(
            paper_bgcolor=PLOTBG,
            font_color=TEXT,
            height=350
        )
        st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Bulk CSV Prediction
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📂 Bulk CSV Prediction" and loaded:
    st.markdown("## 📂 Bulk CSV Prediction")
    st.info("Upload your customer CSV file to predict churn for all customers at once.")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded:
        df = pd.read_csv(uploaded)

        if "customer_id" in df.columns:
            ids = df["customer_id"]
            df  = df.drop(columns=["customer_id"])
        else:
            ids = pd.Series([f"CUST{i}" for i in range(len(df))])

        if "churned" in df.columns:
            df = df.drop(columns=["churned"])

        df_feat = add_features(df)
        df_feat = encode_features(df_feat)

        probs  = model.predict_proba(df_feat)[:, 1]
        preds  = model.predict(df_feat)

        df["customer_id"]    = ids.values
        df["churn_prob_%"]   = (probs * 100).round(1)
        df["prediction"]     = ["Churned" if p == 1 else "Retained" for p in preds]
        df["risk_level"]     = pd.cut(
            probs,
            bins=[0, 0.4, 0.7, 1.0],
            labels=["🟢 Low", "🟡 Medium", "🔴 High"]
        )

        total    = len(df)
        churned  = (preds == 1).sum()
        retained = (preds == 0).sum()

        c1, c2, c3 = st.columns(3)
        for col, (label, val, color) in zip([c1,c2,c3], [
            ("Total Customers", total,    ACCENT),
            ("Predicted Churn", churned,  "#ff4b6e"),
            ("Retained",        retained, "#00cc66"),
        ]):
            with col:
                st.markdown(f"""
                <div class="card">
                    <div class="card-value" style="color:{color}">{val}</div>
                    <div class="card-label">{label}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("---")

        # Show high risk customers first
        st.markdown("### 🔴 High Risk Customers (Top 20)")
        high_risk = df[probs >= 0.7].sort_values(
            "churn_prob_%", ascending=False
        ).head(20)
        st.dataframe(
            high_risk[["customer_id","churn_prob_%","prediction","risk_level"]],
            use_container_width=True
        )

        col1, col2 = st.columns(2)
        with col1:
            risk_counts = df["risk_level"].value_counts().reset_index()
            risk_counts.columns = ["Risk", "Count"]
            fig = px.pie(
                risk_counts, names="Risk", values="Count",
                title="Risk Distribution",
                color="Risk",
                color_discrete_map={
                    "🟢 Low": "#00cc66",
                    "🟡 Medium": "#f0a500",
                    "🔴 High": "#ff4b6e"
                }
            )
            fig.update_layout(paper_bgcolor=PLOTBG, font_color=TEXT)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig2 = px.histogram(
                df, x="churn_prob_%",
                nbins=20,
                title="Churn Probability Distribution",
                color_discrete_sequence=[ACCENT]
            )
            fig2.update_layout(
                paper_bgcolor=PLOTBG,
                plot_bgcolor=PLOTBG,
                font_color=TEXT
            )
            st.plotly_chart(fig2, use_container_width=True)

        csv_out = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Results CSV",
            csv_out, "churn_predictions.csv", "text/csv"
        )

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — Model Performance
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Model Performance" and loaded:
    st.markdown("## 📊 Model Performance")

    c1, c2, c3, c4 = st.columns(4)
    for col, (label, val, color) in zip([c1,c2,c3,c4], [
        ("Accuracy",    f"{report['accuracy']}%",  ACCENT),
        ("ROC-AUC",     f"{report['roc_auc']}%",   "#00cc66"),
        ("Algorithm",   "XGBoost",                  "#f0a500"),
        ("Churn Rate",  f"{report['churn_rate']}%", "#ff4b6e"),
    ]):
        with col:
            st.markdown(f"""
            <div class="card">
                <div class="card-value" style="color:{color}">{val}</div>
                <div class="card-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🔲 Confusion Matrix")
        cm     = report["confusion_matrix"]
        labels = report["labels"]
        fig_cm = go.Figure(go.Heatmap(
            z=cm, x=labels, y=labels,
            colorscale="Blues",
            text=cm, texttemplate="%{text}",
            textfont={"size": 20}
        ))
        fig_cm.update_layout(
            paper_bgcolor=PLOTBG, plot_bgcolor=PLOTBG,
            font_color=TEXT,
            xaxis_title="Predicted",
            yaxis_title="Actual",
            height=400
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with col2:
        st.markdown("### 🔑 Feature Importance")
        feat_imp = report["feature_importance"]
        fig_fi = go.Figure(go.Bar(
            x=list(feat_imp.values()),
            y=list(feat_imp.keys()),
            orientation="h",
            marker_color=ACCENT,
        ))
        fig_fi.update_layout(
            paper_bgcolor=PLOTBG, plot_bgcolor=PLOTBG,
            font_color=TEXT, height=400,
            yaxis=dict(autorange="reversed")
        )
        st.plotly_chart(fig_fi, use_container_width=True)

    st.markdown("### 📋 Per-Class Metrics")
    rpt  = report["report"]
    rows = []
    for label in ["0", "1"]:
        name = "Retained" if label == "0" else "Churned"
        rows.append({
            "Class":     name,
            "Precision": round(rpt[label]["precision"] * 100, 1),
            "Recall":    round(rpt[label]["recall"] * 100, 1),
            "F1-Score":  round(rpt[label]["f1-score"] * 100, 1),
            "Support":   int(rpt[label]["support"]),
        })
    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True
    )