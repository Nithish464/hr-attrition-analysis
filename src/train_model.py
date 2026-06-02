"""
train_model.py  –  HR Attrition Prediction Model
Trains Random Forest + Logistic Regression, evaluates, saves model.
"""

import pandas as pd
import numpy as np
import joblib, os, warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, ConfusionMatrixDisplay)
import matplotlib.pyplot as plt

os.makedirs('../outputs', exist_ok=True)

BG   = '#0A0F1E'
CARD = '#111827'
TEXT = '#F1F5F9'
MUTED= '#94A3B8'
C    = ['#6366F1','#10B981','#F59E0B','#EF4444']

# ── Load & encode ────────────────────────────────────────
df = pd.read_csv('hr_data.csv')

cat_cols = ['gender','department','job_role','education','overtime','business_travel']
le_dict  = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col+'_enc'] = le.fit_transform(df[col])
    le_dict[col]   = le

feature_cols = [
    'age','tenure_years','monthly_income','job_satisfaction',
    'environment_satisfaction','work_life_balance','performance_rating',
    'num_companies_worked','years_since_promotion','distance_from_home',
    'training_last_year','stock_option_level',
    'gender_enc','department_enc','job_role_enc','education_enc',
    'overtime_enc','business_travel_enc'
]

X = df[feature_cols]
y = df['attrition']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")
print(f"Attrition rate (train): {y_train.mean()*100:.1f}%")

# ── Model comparison ─────────────────────────────────────
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
models = {
    'Logistic Regression' : LogisticRegression(max_iter=1000, class_weight='balanced'),
    'Random Forest'       : RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42),
    'Gradient Boosting'   : GradientBoostingClassifier(n_estimators=100, random_state=42),
}

print("\n=== 5-Fold CV ROC-AUC ===")
for name, m in models.items():
    sc = cross_val_score(m, X_train, y_train, cv=skf, scoring='roc_auc')
    print(f"  {name:25s}: {sc.mean():.4f} ± {sc.std():.4f}")

# ── Best model ───────────────────────────────────────────
print("\n=== Training Random Forest (Final) ===")
rf = RandomForestClassifier(
    n_estimators=300, max_depth=12,
    min_samples_split=4, class_weight='balanced',
    random_state=42, n_jobs=-1
)
rf.fit(X_train, y_train)

y_pred  = rf.predict(X_test)
y_proba = rf.predict_proba(X_test)[:,1]

print(classification_report(y_test, y_pred,
      target_names=['Retained','Attrited']))
print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")

# ── Risk score: add to full dataset ──────────────────────
all_proba = rf.predict_proba(X)[:,1]
df['attrition_risk_score'] = np.round(all_proba * 100, 1)
df['risk_level'] = pd.cut(df['attrition_risk_score'],
    bins=[0, 30, 60, 100],
    labels=['Low Risk','Medium Risk','High Risk'])
df.to_csv('../outputs/hr_data_with_risk.csv', index=False)

# ── Save model ───────────────────────────────────────────
joblib.dump(rf,           '../outputs/hr_model.pkl')
joblib.dump(feature_cols, '../outputs/hr_features.pkl')
joblib.dump(le_dict,      '../outputs/hr_encoders.pkl')
print("\nModel saved.")

# ── Evaluation chart ─────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5), facecolor=BG)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=['Retained','Attrited'])
disp.plot(ax=axes[0], colorbar=False, cmap='Blues')
axes[0].set_facecolor(CARD)
axes[0].set_title('Confusion Matrix', color=TEXT, fontsize=11, fontweight='bold')
axes[0].tick_params(colors=MUTED)

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_proba)
auc = roc_auc_score(y_test, y_proba)
axes[1].set_facecolor(CARD)
axes[1].plot(fpr, tpr, color=C[0], lw=2.5, label=f'AUC = {auc:.3f}')
axes[1].plot([0,1],[0,1],'--', color='#475569', lw=1.2)
axes[1].fill_between(fpr, tpr, alpha=0.12, color=C[0])
axes[1].set_xlabel('False Positive Rate', color=MUTED, fontsize=9)
axes[1].set_ylabel('True Positive Rate',  color=MUTED, fontsize=9)
axes[1].set_title('ROC Curve', color=TEXT, fontsize=11, fontweight='bold')
axes[1].legend(facecolor=CARD, labelcolor=TEXT, fontsize=10)
axes[1].tick_params(colors=MUTED)
axes[1].spines[['top','right','left','bottom']].set_visible(False)

# Feature importance
fi = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=True).tail(12)
axes[2].set_facecolor(CARD)
colors_fi = [C[0] if v > fi.mean() else '#334155' for v in fi.values]
axes[2].barh(fi.index, fi.values, color=colors_fi, alpha=0.85)
axes[2].set_title('Top Feature Importance', color=TEXT, fontsize=11, fontweight='bold')
axes[2].tick_params(colors=MUTED, labelsize=8)
axes[2].spines[['top','right','left','bottom']].set_visible(False)
axes[2].grid(axis='x', color='#1F2937', lw=0.5)

fig.suptitle('HR Attrition Model Evaluation', color=TEXT,
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('../outputs/05_model_eval.png', dpi=150,
            bbox_inches='tight', facecolor=BG)
plt.close()
print("✅ Model evaluation chart saved.")
