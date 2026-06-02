"""
dashboard.py  –  HR Attrition Analytics Dashboard
Run: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import joblib, os, warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="HR Attrition Dashboard",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  .stApp { background: #0A0F1E; color: #F1F5F9; }

  section[data-testid="stSidebar"] {
    background: #111827 !important;
    border-right: 1px solid #1F2937;
  }
  section[data-testid="stSidebar"] * { color: #CBD5E1 !important; }

  .kpi-card {
    background: linear-gradient(135deg, #111827 0%, #0A0F1E 100%);
    border: 1px solid #1F2937;
    border-radius: 16px;
    padding: 20px 18px;
    text-align: center;
    position: relative;
    overflow: hidden;
  }
  .kpi-card::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0;
    height: 3px;
  }
  .kpi-red::before   { background: linear-gradient(90deg, #EF4444, #F97316); }
  .kpi-green::before { background: linear-gradient(90deg, #10B981, #06B6D4); }
  .kpi-blue::before  { background: linear-gradient(90deg, #6366F1, #8B5CF6); }
  .kpi-amber::before { background: linear-gradient(90deg, #F59E0B, #EF4444); }
  .kpi-purple::before{ background: linear-gradient(90deg, #8B5CF6, #EC4899); }

  .kpi-val  { font-size: 30px; font-weight: 700; margin: 6px 0 4px; }
  .kpi-lbl  { font-size: 11px; color: #64748B; font-weight: 600;
              text-transform: uppercase; letter-spacing: 0.07em; }
  .kpi-sub  { font-size: 12px; color: #94A3B8; margin-top: 4px; }

  .section-title {
    font-size: 17px; font-weight: 600; color: #F1F5F9;
    border-left: 3px solid #6366F1;
    padding-left: 10px; margin: 24px 0 14px;
  }

  .risk-high   { background:#2D1515; border:1px solid #EF4444; color:#FCA5A5;
                 border-radius:8px; padding:6px 14px; font-size:12px; font-weight:600; }
  .risk-med    { background:#2D2115; border:1px solid #F59E0B; color:#FCD34D;
                 border-radius:8px; padding:6px 14px; font-size:12px; font-weight:600; }
  .risk-low    { background:#0F2D1F; border:1px solid #10B981; color:#6EE7B7;
                 border-radius:8px; padding:6px 14px; font-size:12px; font-weight:600; }

  .insight-card {
    background: #111827; border: 1px solid #1F2937;
    border-radius: 12px; padding: 14px 18px;
    font-size: 13px; color: #CBD5E1; line-height: 1.7;
    margin-bottom: 10px;
  }
  .insight-card b { color: #F1F5F9; }

  .stTabs [data-baseweb="tab-list"] {
    background: #111827; border-radius: 12px; gap: 4px; padding: 4px;
  }
  .stTabs [data-baseweb="tab"] {
    color: #64748B; border-radius: 8px; padding: 8px 20px; font-size: 13px;
  }
  .stTabs [aria-selected="true"] {
    background: #6366F1 !important; color: white !important;
  }
  .stSelectbox > div > div {
    background: #111827 !important; border-color: #1F2937 !important;
    color: #F1F5F9 !important;
  }
  div[data-testid="stMetric"] {
    background: #111827; border: 1px solid #1F2937; border-radius: 10px; padding: 12px;
  }
</style>
""", unsafe_allow_html=True)

BG   = '#0A0F1E'
CARD = '#111827'
TEXT = '#F1F5F9'
MUTED= '#94A3B8'
RED  = '#EF4444'
GRN  = '#10B981'
C    = ['#6366F1','#06B6D4','#10B981','#F59E0B','#EF4444','#8B5CF6','#EC4899']

# ── Load ─────────────────────────────────────────────────
@st.cache_data
def load_data():
    path = '../outputs/hr_data_with_risk.csv'
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.read_csv('hr_data.csv')

@st.cache_resource
def load_model():
    m  = joblib.load('../outputs/hr_model.pkl')
    ft = joblib.load('../outputs/hr_features.pkl')
    le = joblib.load('../outputs/hr_encoders.pkl')
    return m, ft, le

df = load_data()
try:
    model, feature_cols, le_dict = load_model()
    model_loaded = True
except:
    model_loaded = False

# ── Sidebar ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 Filters")
    st.markdown("---")
    depts   = ['All'] + sorted(df['department'].unique().tolist())
    sel_dep = st.selectbox("Department", depts)
    genders = ['All','Male','Female']
    sel_gen = st.selectbox("Gender", genders)
    age_rng = st.slider("Age Range", int(df['age'].min()),
                        int(df['age'].max()), (22, 55))
    if 'risk_level' in df.columns:
        risks   = ['All','High Risk','Medium Risk','Low Risk']
        sel_risk= st.selectbox("Risk Level", risks)
    else:
        sel_risk = 'All'
    st.markdown("---")
    st.markdown("<span style='color:#64748B;font-size:12px'>HR Analytics v3.0<br>Portfolio Project #3</span>",
                unsafe_allow_html=True)

fdf = df.copy()
if sel_dep != 'All':  fdf = fdf[fdf['department'] == sel_dep]
if sel_gen != 'All':  fdf = fdf[fdf['gender'] == sel_gen]
fdf = fdf[(fdf['age'] >= age_rng[0]) & (fdf['age'] <= age_rng[1])]
if sel_risk != 'All' and 'risk_level' in fdf.columns:
    fdf = fdf[fdf['risk_level'] == sel_risk]

# ── Header ───────────────────────────────────────────────
st.markdown("""
<div style='padding:20px 0 8px'>
  <h1 style='color:#F1F5F9;font-size:28px;font-weight:700;margin:0'>
    👥 HR Attrition Analytics
  </h1>
  <p style='color:#64748B;margin:4px 0 0;font-size:14px'>
    Employee Retention Intelligence · Predict · Analyse · Act
  </p>
</div>
""", unsafe_allow_html=True)
st.markdown("---")

# ── KPI Row ──────────────────────────────────────────────
total     = len(fdf)
attrited  = fdf['attrition'].sum()
retained  = total - attrited
att_rate  = attrited / total * 100
avg_inc   = fdf['monthly_income'].mean()
avg_ten   = fdf['tenure_years'].mean()

if 'risk_level' in fdf.columns:
    high_risk = (fdf['risk_level'] == 'High Risk').sum()
else:
    high_risk = 0

c1,c2,c3,c4,c5 = st.columns(5)
cards = [
    (c1, f"{total:,}",         "Total Employees",   "kpi-blue",   "Active workforce"),
    (c2, f"{att_rate:.1f}%",   "Attrition Rate",    "kpi-red",    f"{attrited} left"),
    (c3, f"₹{avg_inc/1000:.0f}K","Avg Monthly Income","kpi-green", "Per employee"),
    (c4, f"{avg_ten:.1f} yrs", "Avg Tenure",        "kpi-amber",  "Workforce maturity"),
    (c5, f"{high_risk}",       "High Risk Employees","kpi-purple", "Need intervention"),
]
for col, val, lbl, cls, sub in cards:
    col.markdown(f"""
    <div class='kpi-card {cls}'>
      <div class='kpi-lbl'>{lbl}</div>
      <div class='kpi-val'>{val}</div>
      <div class='kpi-sub'>{sub}</div>
    </div>""", unsafe_allow_html=True)

st.markdown("")

# ── Tabs ─────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview", "🏢 Department", "😊 Satisfaction", "⚠️ Risk Tracker", "🔮 Predict"
])

def dark_fig(w=12, h=4.5):
    fig, ax = plt.subplots(figsize=(w, h), facecolor=BG)
    ax.set_facecolor(CARD)
    return fig, ax

def style(ax, title='', xlabel='', ylabel=''):
    ax.set_facecolor(CARD)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.spines[['top','right','left','bottom']].set_visible(False)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.set_title(title, color=TEXT, fontsize=12, fontweight='bold', pad=10)
    ax.grid(axis='y', color='#1F2937', lw=0.5, alpha=0.8)

# ────────────────────────────────────────────────────────
# TAB 1 — OVERVIEW
# ────────────────────────────────────────────────────────
with tab1:
    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("<div class='section-title'>Attrition Split</div>", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(4.5, 4.5), facecolor=BG)
        ax.set_facecolor(BG)
        vals = [retained, attrited]
        wedges, _, autos = ax.pie(
            vals, autopct='%1.1f%%', startangle=90,
            colors=[GRN, RED],
            wedgeprops=dict(width=0.55, edgecolor=BG, linewidth=2.5),
            textprops=dict(color=TEXT, fontsize=10))
        for a in autos: a.set_color(BG); a.set_fontweight('bold')
        ax.text(0, 0, f'{att_rate:.1f}%\nAttrition', ha='center', va='center',
                color=TEXT, fontsize=13, fontweight='bold', linespacing=1.4)
        ax.legend(['Retained','Attrited'], facecolor=CARD, labelcolor=TEXT,
                  fontsize=9, loc='lower center', ncol=2, bbox_to_anchor=(0.5,-0.05))
        st.pyplot(fig, use_container_width=True); plt.close()

    with col2:
        st.markdown("<div class='section-title'>Department Attrition Rate</div>", unsafe_allow_html=True)
        dept_r = fdf.groupby('department')['attrition'].mean()*100
        dept_r = dept_r.sort_values(ascending=True)
        fig, ax = dark_fig(8, 4.5)
        colors_d = [RED if v > att_rate else GRN for v in dept_r.values]
        bars = ax.barh(dept_r.index, dept_r.values, color=colors_d, alpha=0.85, zorder=3)
        for b in bars:
            ax.text(b.get_width()+0.2, b.get_y()+b.get_height()/2,
                    f'{b.get_width():.1f}%', va='center', color=MUTED, fontsize=9)
        ax.axvline(att_rate, color='#374151', lw=1.5, linestyle='--')
        style(ax, '', xlabel='Attrition %')
        ax.tick_params(axis='y', colors=TEXT)
        st.pyplot(fig, use_container_width=True); plt.close()

    col3, col4 = st.columns(2)
    with col3:
        st.markdown("<div class='section-title'>Age Distribution</div>", unsafe_allow_html=True)
        fig, ax = dark_fig(6, 3.5)
        att1 = fdf[fdf['attrition']==1]; att0 = fdf[fdf['attrition']==0]
        ax.hist(att0['age'], bins=20, color=GRN, alpha=0.65, label='Retained', density=True)
        ax.hist(att1['age'], bins=20, color=RED, alpha=0.65, label='Attrited',  density=True)
        style(ax, 'Age Distribution by Attrition', xlabel='Age', ylabel='Density')
        ax.legend(facecolor=CARD, labelcolor=TEXT, fontsize=9)
        st.pyplot(fig, use_container_width=True); plt.close()

    with col4:
        st.markdown("<div class='section-title'>Income vs Attrition</div>", unsafe_allow_html=True)
        fig, ax = dark_fig(6, 3.5)
        data_box = [att0['monthly_income']/1000, att1['monthly_income']/1000]
        bp = ax.boxplot(data_box, patch_artist=True, widths=0.4,
                        medianprops=dict(color='white', lw=2))
        for patch, color in zip(bp['boxes'], [GRN, RED]):
            patch.set_facecolor(color); patch.set_alpha(0.75)
        for el in ['whiskers','caps']:
            for b in bp[el]: b.set_color(MUTED)
        ax.set_xticklabels(['Retained','Attrited'], color=TEXT)
        style(ax, 'Monthly Income (₹K)', ylabel='₹ Thousands')
        st.pyplot(fig, use_container_width=True); plt.close()

# ────────────────────────────────────────────────────────
# TAB 2 — DEPARTMENT
# ────────────────────────────────────────────────────────
with tab2:
    st.markdown("<div class='section-title'>Department Deep Dive</div>", unsafe_allow_html=True)

    pivot = fdf.groupby(['department','job_satisfaction'])['attrition'].mean()*100
    pivot = pivot.unstack().fillna(0)
    fig, ax = plt.subplots(figsize=(12, 4.5), facecolor=BG)
    ax.set_facecolor(CARD)
    im = ax.imshow(pivot.values, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=45)
    ax.set_xticks(range(4))
    ax.set_xticklabels(['Low','Medium','High','Very High'], color=TEXT, fontsize=10)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, color=TEXT, fontsize=10)
    for i in range(len(pivot.index)):
        for j in range(4):
            ax.text(j, i, f'{pivot.values[i,j]:.0f}%',
                    ha='center', va='center', color='black',
                    fontsize=9.5, fontweight='bold')
    cbar = plt.colorbar(im, ax=ax)
    cbar.ax.tick_params(colors=MUTED)
    cbar.set_label('Attrition %', color=MUTED, fontsize=9)
    ax.set_title('Attrition Heatmap — Department × Job Satisfaction',
                 color=TEXT, fontsize=12, fontweight='bold', pad=10)
    ax.spines[['top','right','left','bottom']].set_visible(False)
    st.pyplot(fig, use_container_width=True); plt.close()

    col1, col2 = st.columns(2)
    with col1:
        dept_inc = fdf.groupby('department')['monthly_income'].mean().sort_values(ascending=True)
        fig, ax = dark_fig(6, 4)
        ax.barh(dept_inc.index, dept_inc.values/1000, color=C[0], alpha=0.85)
        style(ax, 'Avg Income by Department (₹K)', xlabel='₹ Thousands')
        ax.tick_params(axis='y', colors=TEXT)
        st.pyplot(fig, use_container_width=True); plt.close()

    with col2:
        dept_ten = fdf.groupby('department')['tenure_years'].mean().sort_values(ascending=True)
        fig, ax = dark_fig(6, 4)
        ax.barh(dept_ten.index, dept_ten.values, color=C[2], alpha=0.85)
        style(ax, 'Avg Tenure by Department (Years)', xlabel='Years')
        ax.tick_params(axis='y', colors=TEXT)
        st.pyplot(fig, use_container_width=True); plt.close()

# ────────────────────────────────────────────────────────
# TAB 3 — SATISFACTION
# ────────────────────────────────────────────────────────
with tab3:
    att1 = fdf[fdf['attrition']==1]; att0 = fdf[fdf['attrition']==0]
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='section-title'>Satisfaction Scores</div>", unsafe_allow_html=True)
        cols_s = ['job_satisfaction','environment_satisfaction','work_life_balance']
        lbls_s = ['Job Satisfaction','Env Satisfaction','Work-Life Balance']
        x = np.arange(len(lbls_s)); w = 0.35
        m0 = [att0[c].mean() for c in cols_s]
        m1 = [att1[c].mean() for c in cols_s]
        fig, ax = dark_fig(6.5, 4)
        ax.bar(x-w/2, m0, w, color=GRN, alpha=0.85, label='Retained', zorder=3)
        ax.bar(x+w/2, m1, w, color=RED, alpha=0.85, label='Attrited',  zorder=3)
        ax.set_xticks(x); ax.set_xticklabels(lbls_s, color=TEXT, fontsize=9)
        style(ax, 'Avg Satisfaction (1–4 scale)', ylabel='Score')
        ax.legend(facecolor=CARD, labelcolor=TEXT, fontsize=9)
        ax.set_ylim(0, 4.5)
        st.pyplot(fig, use_container_width=True); plt.close()

    with col2:
        st.markdown("<div class='section-title'>Overtime Impact</div>", unsafe_allow_html=True)
        ot = fdf.groupby('overtime')['attrition'].mean()*100
        fig, ax = dark_fig(6.5, 4)
        colors_ot = [GRN if v < att_rate else RED for v in ot.values]
        bars = ax.bar(ot.index, ot.values, color=colors_ot, alpha=0.85, zorder=3, width=0.4)
        for i, v in enumerate(ot.values):
            ax.text(i, v+0.5, f'{v:.1f}%', ha='center',
                    color=TEXT, fontsize=13, fontweight='bold')
        ax.axhline(att_rate, color='#374151', lw=1.5, linestyle='--')
        style(ax, 'Attrition Rate: Overtime vs No Overtime', ylabel='Attrition %')
        ax.tick_params(axis='x', colors=TEXT)
        st.pyplot(fig, use_container_width=True); plt.close()

    st.markdown("<div class='section-title'>Business Travel Impact</div>", unsafe_allow_html=True)
    bt = fdf.groupby('business_travel')['attrition'].mean()*100
    bt = bt.sort_values(ascending=False)
    fig, ax = dark_fig(10, 3.5)
    bars = ax.bar(range(len(bt)), bt.values,
                  color=[RED, C[3], GRN], alpha=0.85, zorder=3, width=0.45)
    ax.set_xticks(range(len(bt)))
    ax.set_xticklabels([x.replace('_',' ') for x in bt.index], color=TEXT)
    for b in bars:
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.3,
                f'{b.get_height():.1f}%', ha='center',
                color=TEXT, fontsize=12, fontweight='bold')
    ax.axhline(att_rate, color='#374151', lw=1.5, linestyle='--')
    style(ax, 'Attrition by Business Travel Frequency', ylabel='Attrition %')
    st.pyplot(fig, use_container_width=True); plt.close()

# ────────────────────────────────────────────────────────
# TAB 4 — RISK TRACKER
# ────────────────────────────────────────────────────────
with tab4:
    st.markdown("<div class='section-title'>⚠️ High Risk Employee Tracker</div>", unsafe_allow_html=True)

    if 'risk_level' in fdf.columns and 'attrition_risk_score' in fdf.columns:
        col1, col2, col3 = st.columns(3)
        for col, level, cls in [
            (col1,'High Risk','risk-high'),
            (col2,'Medium Risk','risk-med'),
            (col3,'Low Risk','risk-low')]:
            cnt = (fdf['risk_level'] == level).sum()
            col.markdown(f"<div class='{cls}' style='text-align:center;padding:14px;border-radius:10px'>"
                         f"<div style='font-size:26px;font-weight:700'>{cnt}</div>"
                         f"<div style='font-size:12px;margin-top:4px'>{level}</div></div>",
                         unsafe_allow_html=True)

        st.markdown("")
        high_risk_df = fdf[fdf['risk_level']=='High Risk']\
            [['employee_id','department','job_role','age','tenure_years',
              'monthly_income','overtime','attrition_risk_score']]\
            .sort_values('attrition_risk_score', ascending=False)\
            .head(30).reset_index(drop=True)
        high_risk_df.columns = ['Employee ID','Department','Role','Age',
                                 'Tenure (yrs)','Income (₹)','Overtime','Risk Score']
        st.dataframe(high_risk_df, use_container_width=True,
                     column_config={
                         "Risk Score": st.column_config.ProgressColumn(
                             "Risk Score", min_value=0, max_value=100)})

        st.markdown("<div class='insight-card'>💡 <b>Retention Actions for High Risk:</b><br>"
                    "• Immediate 1:1 with manager for employees with Risk Score > 75<br>"
                    "• Review compensation for High Risk + Low Income employees<br>"
                    "• Reduce overtime assignments where possible<br>"
                    "• Fast-track promotion review for those with 5+ years since last promo"
                    "</div>", unsafe_allow_html=True)
    else:
        st.info("Run `python src/train_model.py` to generate risk scores.")

# ────────────────────────────────────────────────────────
# TAB 5 — PREDICT
# ────────────────────────────────────────────────────────
with tab5:
    st.markdown("<div class='section-title'>🔮 Predict Employee Attrition Risk</div>",
                unsafe_allow_html=True)

    if model_loaded:
        col1, col2, col3 = st.columns(3)
        with col1:
            age_i    = st.slider("Age", 22, 60, 30)
            tenure_i = st.slider("Tenure (years)", 0, 35, 3)
            income_i = st.number_input("Monthly Income (₹)", 15000, 250000, 45000, step=5000)
            job_sat_i= st.select_slider("Job Satisfaction", [1,2,3,4], value=3)
        with col2:
            env_sat_i= st.select_slider("Environment Satisfaction", [1,2,3,4], value=3)
            wlb_i    = st.select_slider("Work-Life Balance", [1,2,3,4], value=3)
            overtime_i  = st.selectbox("Overtime", ['No','Yes'])
            travel_i    = st.selectbox("Business Travel", ['Non-Travel','Travel_Rarely','Travel_Frequently'])
        with col3:
            dept_i   = st.selectbox("Department", sorted(df['department'].unique()))
            role_i   = st.selectbox("Job Role", sorted(df['job_role'].unique()))
            gender_i = st.selectbox("Gender", ['Male','Female'])
            edu_i    = st.selectbox("Education", ['Below College','College','Bachelor','Master','Doctor'])
            promo_i  = st.slider("Years Since Promotion", 0, 10, 1)
            dist_i   = st.slider("Distance from Home (km)", 1, 30, 5)
            stock_i  = st.select_slider("Stock Option Level", [0,1,2,3], value=1)
            ncomp_i  = st.slider("No. of Companies Worked", 1, 9, 2)
            train_i  = st.slider("Trainings Last Year", 0, 6, 2)

        if st.button("🔮 Predict Attrition Risk", type="primary", use_container_width=True):
            def safe_encode(le_dict, col, val):
                le = le_dict[col]
                if val in le.classes_:
                    return int(le.transform([val])[0])
                return 0

            inp = {
                'age': age_i, 'tenure_years': tenure_i, 'monthly_income': income_i,
                'job_satisfaction': job_sat_i, 'environment_satisfaction': env_sat_i,
                'work_life_balance': wlb_i, 'performance_rating': 3,
                'num_companies_worked': ncomp_i, 'years_since_promotion': promo_i,
                'distance_from_home': dist_i, 'training_last_year': train_i,
                'stock_option_level': stock_i,
                'gender_enc'        : safe_encode(le_dict, 'gender', gender_i),
                'department_enc'    : safe_encode(le_dict, 'department', dept_i),
                'job_role_enc'      : safe_encode(le_dict, 'job_role', role_i),
                'education_enc'     : safe_encode(le_dict, 'education', edu_i),
                'overtime_enc'      : safe_encode(le_dict, 'overtime', overtime_i),
                'business_travel_enc': safe_encode(le_dict, 'business_travel', travel_i),
            }
            X_inp = pd.DataFrame([inp])[feature_cols]
            prob  = model.predict_proba(X_inp)[0][1] * 100

            if prob >= 60:
                st.markdown(f"<div class='risk-high' style='font-size:18px;padding:18px;text-align:center'>"
                            f"🔴 HIGH RISK — {prob:.1f}% Attrition Probability</div>",
                            unsafe_allow_html=True)
                st.markdown("<div class='insight-card'><b>🚨 Immediate Actions Required:</b><br>"
                            "• Schedule urgent 1:1 with direct manager this week<br>"
                            "• Review compensation against market benchmark<br>"
                            "• Check overtime load — reduce if >20 hrs/week<br>"
                            "• Assign retention bonus or promotion fast-track</div>",
                            unsafe_allow_html=True)
            elif prob >= 35:
                st.markdown(f"<div class='risk-med' style='font-size:18px;padding:18px;text-align:center'>"
                            f"🟡 MEDIUM RISK — {prob:.1f}% Attrition Probability</div>",
                            unsafe_allow_html=True)
                st.markdown("<div class='insight-card'><b>⚠️ Proactive Steps:</b><br>"
                            "• Monthly check-in with manager<br>"
                            "• Offer skill development / training programs<br>"
                            "• Review work-life balance concerns<br>"
                            "• Consider flexible working arrangements</div>",
                            unsafe_allow_html=True)
            else:
                st.markdown(f"<div class='risk-low' style='font-size:18px;padding:18px;text-align:center'>"
                            f"🟢 LOW RISK — {prob:.1f}% Attrition Probability</div>",
                            unsafe_allow_html=True)
                st.markdown("<div class='insight-card'><b>✅ Employee is Stable:</b><br>"
                            "• Continue regular engagement programs<br>"
                            "• Opportunity for mentoring junior employees<br>"
                            "• Consider for leadership development pipeline</div>",
                            unsafe_allow_html=True)

            st.progress(int(min(prob, 100)))
    else:
        st.info("Run `python src/train_model.py` first to enable predictions.")
