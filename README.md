# 📉 Customer Churn Prediction Dashboard

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?style=flat-square&logo=streamlit)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-green?style=flat-square)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=flat-square)

---

## 📌 Overview
A Machine Learning powered dashboard that predicts which customers
are likely to churn in the next billing cycle and recommends
smart retention actions to reduce customer loss.

---

## 🎯 Problem Statement
Businesses lose thousands of customers every month.
Manual analysis is too slow and expensive.
This project predicts churn early so businesses can
take action before the customer leaves.

---

## 🏢 Industry Use Cases
| Industry | Use Case |
|----------|----------|
| Telecom | Predict mobile plan cancellations |
| OTT / Netflix | Predict subscription cancellations |
| SaaS | Predict software plan downgrades |
| Fintech | Predict account closures |
| D2C Brands | Predict repeat purchase drop-off |

---

## 🛠️ Tech Stack
| Tool | Purpose |
|------|---------|
| Python 3.x | Core language |
| Pandas / NumPy | Data processing |
| Scikit-learn | Preprocessing pipeline |
| XGBoost | Churn classification model |
| Streamlit | Interactive dashboard |
| Plotly | Charts and visualizations |
| Joblib | Model saving and loading |

---

---

## ⚙️ Installation
```bash
# 1. Clone the repo
git clone https://github.com/Mohit200410/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction

# 2. Install libraries
pip install -r requirements.txt

# 3. Run the project
python main.py
```

---

## 🚀 How to Run
```bash
python main.py
```
Dashboard opens at → **http://localhost:8501**

---

## 📊 Dashboard Features
| Page | Feature |
|------|---------|
| 🏠 Overview | Churn stats, feature importance, retention guide |
| 🔍 Predict Single | Fill customer details → get churn probability + gauge |
| 📂 Bulk CSV | Upload CSV → analyze all customers → download results |
| 📊 Model Performance | Accuracy, ROC-AUC, confusion matrix, per-class metrics |
| 🌙☀️ Toggle | Dark and Light mode |

---

## 🎯 Model Results
| Metric | Score |
|--------|-------|
| Accuracy | 80%+ |
| ROC-AUC | 90%+ |
| Algorithm | XGBoost Classifier |
| Features | 21 + 5 engineered |
| Classes | Churned / Retained |

---

## 💡 Engineered Features
| Feature | Description |
|---------|-------------|
| engagement_rate | Active days / 30 |
| usage_per_login | Usage hours per login session |
| support_intensity | Tickets + 3x SLA breaches |
| email_ctr | Email clicks / email opens |
| price_to_tenure | Billing amount / tenure months |

---

## 🔁 Retention Actions
| Risk Level | Action |
|------------|--------|
| 🔴 High Risk | Retention discount, priority support, plan downgrade |
| 🟡 Medium Risk | AutoPay incentive, re-engagement email |
| 🟢 Low Risk | No action needed, upsell opportunity |

---

## 📚 Learning Outcomes
- Synthetic dataset generation
- Feature engineering for churn
- XGBoost classification
- Class imbalance handling
- Interactive ML dashboard
- End-to-end project deployment

---
