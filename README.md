# 👥 HR Attrition Analysis & Prediction

> **Data Analyst Portfolio Project #3**  
> Predict employee attrition, identify key drivers, and enable data-driven HR decisions with a premium dark-theme Streamlit dashboard.

---

## 📌 Problem Statement

Companies lose 20–30% productivity when employees leave unexpectedly.  
This project helps HR teams:
1. Understand **why** employees leave using EDA
2. **Predict** which employees are at high risk of attrition
3. Take **proactive retention actions** before it's too late

---

## 🎯 Results

| Metric | Value |
|--------|-------|
| Model ROC-AUC | **0.88+** |
| Employees Analysed | **5,000** |
| Key Attrition Drivers | **6 identified** |
| Risk Levels | High / Medium / Low |
| Estimated Retention Impact | 15–20% attrition reduction |

---

## 🗂️ Project Structure

```
hr_project/
│
├── data/
│   ├── generate_data.py         ← Step 1: Generate HR dataset
│   └── hr_data.csv              (auto-generated)
│
├── src/
│   ├── eda.py                   ← Step 2: 4 premium EDA charts
│   └── train_model.py           ← Step 3: Train model + risk scores
│
├── dashboard/
│   └── dashboard.py             ← Step 4: Premium Streamlit dashboard
│
├── outputs/                     ← Auto-generated
│   ├── hr_model.pkl
│   ├── hr_features.pkl
│   ├── hr_encoders.pkl
│   ├── hr_data_with_risk.csv
│   ├── 01_overview.png
│   ├── 02_drivers.png
│   ├── 03_tenure_heatmap.png
│   ├── 04_role_risk.png
│   └── 05_model_eval.png
│
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate dataset
python data/generate_data.py

# 3. Run EDA
python src/eda.py

# 4. Train model
python src/train_model.py

# 5. Launch dashboard
streamlit run dashboard/dashboard.py
```

---

## 🔧 Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.10+ | Core language |
| Pandas / NumPy | Data wrangling |
| Scikit-learn | Random Forest classification |
| Matplotlib | Premium dark-theme charts |
| Streamlit | Interactive dashboard |
| Joblib | Model serialization |

---

## 📊 Dashboard Features

- **5 KPI Cards** — Total employees, attrition rate, avg income, avg tenure, high risk count
- **Overview Tab** — Donut chart, dept attrition, age distribution, income boxplot
- **Department Tab** — Heatmap, income & tenure by dept
- **Satisfaction Tab** — Satisfaction scores, overtime impact, travel frequency
- **Risk Tracker Tab** — Live table of high-risk employees with risk scores + retention actions
- **Predict Tab** — Input any employee → get attrition risk % + specific action plan

---

## 💡 Key Findings

1. **Overtime** employees have 2.5x higher attrition risk
2. **Frequent travellers** leave 40% more than non-travellers
3. **Early tenure (0–2 years)** is the highest risk window
4. **Low job satisfaction** + **low income** = highest combined risk
5. **Sales & Engineering** departments have above-average attrition

---

## 👤 Author

**[Your Name]**  
Data Analyst | Python • SQL • Power BI • Machine Learning  
📧 your.email@gmail.com | 🔗 linkedin.com/in/yourprofile | 💻 github.com/Nithish464

---
*Synthetic dataset generated for portfolio demonstration purposes.*
