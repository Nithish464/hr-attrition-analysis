"""
eda.py  –  HR Attrition EDA
8 premium dark-theme charts saved to outputs/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import warnings, os
warnings.filterwarnings('ignore')

os.makedirs('../outputs', exist_ok=True)

BG   = '#0A0F1E'
CARD = '#111827'
TEXT = '#F1F5F9'
MUTED= '#94A3B8'
C    = ['#6366F1','#06B6D4','#10B981','#F59E0B','#EF4444','#8B5CF6','#EC4899']
RED  = '#EF4444'
GRN  = '#10B981'

def style(ax, title='', xlabel='', ylabel=''):
    ax.set_facecolor(CARD)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.spines[['top','right','left','bottom']].set_visible(False)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.set_title(title, color=TEXT, fontsize=11, fontweight='bold', pad=10)
    ax.grid(axis='y', color='#1F2937', linewidth=0.5, alpha=0.8)

df = pd.read_csv('hr_data.csv')
att1 = df[df['attrition']==1]
att0 = df[df['attrition']==0]
rate = df['attrition'].mean()*100
print(f"Loaded {len(df):,} employees | Attrition: {rate:.1f}%")

# ══════════════════════════════════════════
# CHART 1 — Overall KPI Overview (4-panel)
# ══════════════════════════════════════════
fig = plt.figure(figsize=(16, 9), facecolor=BG)
gs  = GridSpec(2, 4, figure=fig, hspace=0.5, wspace=0.4)

# 1a. Donut — attrition split
ax = fig.add_subplot(gs[0, 0])
ax.set_facecolor(BG)
vals = [len(att0), len(att1)]
wedges, _, autos = ax.pie(
    vals, autopct='%1.1f%%', startangle=90,
    colors=[GRN, RED],
    wedgeprops=dict(width=0.55, edgecolor=BG, linewidth=2),
    textprops=dict(color=TEXT, fontsize=9))
for a in autos: a.set_color(BG); a.set_fontweight('bold')
ax.set_title('Attrition Split', color=TEXT, fontsize=10, fontweight='bold')
ax.legend(['Retained','Attrited'], facecolor=CARD,
          labelcolor=TEXT, fontsize=8, loc='lower center',
          ncol=2, bbox_to_anchor=(0.5,-0.08))

# 1b. Dept attrition rate
ax2 = fig.add_subplot(gs[0, 1:3])
dept_rate = df.groupby('department')['attrition'].mean()*100
dept_rate = dept_rate.sort_values(ascending=True)
colors_d  = [RED if v > rate else GRN for v in dept_rate.values]
bars = ax2.barh(dept_rate.index, dept_rate.values,
                color=colors_d, alpha=0.85, zorder=3)
for b in bars:
    ax2.text(b.get_width()+0.3, b.get_y()+b.get_height()/2,
             f'{b.get_width():.1f}%', va='center',
             color=MUTED, fontsize=8.5)
ax2.axvline(rate, color='#475569', lw=1.5, linestyle='--')
ax2.text(rate+0.2, -0.6, f'Avg {rate:.1f}%', color=MUTED, fontsize=8)
style(ax2, 'Attrition Rate by Department (%)', xlabel='Attrition %')
ax2.tick_params(axis='y', colors=TEXT)

# 1c. Age distribution
ax3 = fig.add_subplot(gs[0, 3])
ax3.hist(att0['age'], bins=20, color=GRN, alpha=0.65, label='Retained', density=True)
ax3.hist(att1['age'], bins=20, color=RED, alpha=0.65, label='Attrited',  density=True)
style(ax3, 'Age Distribution', xlabel='Age')
ax3.legend(facecolor=CARD, labelcolor=TEXT, fontsize=8)

# 1d. Income boxplot
ax4 = fig.add_subplot(gs[1, 0:2])
data_box = [att0['monthly_income']/1000, att1['monthly_income']/1000]
bp = ax4.boxplot(data_box, patch_artist=True, widths=0.4,
                 medianprops=dict(color='white', lw=2))
for patch, color in zip(bp['boxes'], [GRN, RED]):
    patch.set_facecolor(color); patch.set_alpha(0.75)
for elem in ['whiskers','caps','fliers']:
    for b in bp[elem]: b.set_color(MUTED)
ax4.set_xticklabels(['Retained','Attrited'])
style(ax4, 'Monthly Income vs Attrition (₹K)', ylabel='Income (₹ Thousands)')
ax4.tick_params(axis='x', colors=TEXT)

# 1e. Satisfaction scores
ax5 = fig.add_subplot(gs[1, 2:4])
cols_sat = ['job_satisfaction','environment_satisfaction','work_life_balance']
labels_s = ['Job Sat','Env Sat','WLB']
x = np.arange(len(labels_s)); w = 0.35
m0 = [att0[c].mean() for c in cols_sat]
m1 = [att1[c].mean() for c in cols_sat]
ax5.bar(x-w/2, m0, w, color=GRN, alpha=0.85, label='Retained', zorder=3)
ax5.bar(x+w/2, m1, w, color=RED, alpha=0.85, label='Attrited',  zorder=3)
ax5.set_xticks(x); ax5.set_xticklabels(labels_s, color=TEXT)
style(ax5, 'Avg Satisfaction Scores (1–4)', ylabel='Score')
ax5.legend(facecolor=CARD, labelcolor=TEXT, fontsize=9)
ax5.set_ylim(0, 4.5)

fig.suptitle('HR Attrition — Overview Dashboard',
             color=TEXT, fontsize=15, fontweight='bold')
plt.savefig('../outputs/01_overview.png', dpi=150,
            bbox_inches='tight', facecolor=BG)
plt.close()
print("✅ Chart 1 saved")

# ══════════════════════════════════════════
# CHART 2 — Overtime & Travel Impact
# ══════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor=BG)

# Overtime
ot = df.groupby('overtime')['attrition'].mean()*100
axes[0].bar(ot.index, ot.values,
            color=[GRN if v < rate else RED for v in ot.values],
            alpha=0.85, zorder=3, width=0.4)
for i, v in enumerate(ot.values):
    axes[0].text(i, v+0.5, f'{v:.1f}%', ha='center',
                 color=TEXT, fontsize=11, fontweight='bold')
style(axes[0], 'Attrition by Overtime', ylabel='Attrition %')
axes[0].tick_params(axis='x', colors=TEXT)
axes[0].axhline(rate, color='#475569', lw=1.2, linestyle='--')

# Business travel
bt = df.groupby('business_travel')['attrition'].mean()*100
bt = bt.sort_values(ascending=False)
bars = axes[1].bar(range(len(bt)), bt.values,
                   color=[RED, C[3], GRN], alpha=0.85, zorder=3, width=0.5)
axes[1].set_xticks(range(len(bt)))
axes[1].set_xticklabels([x.replace('_',' ') for x in bt.index],
                         color=TEXT, fontsize=8.5)
for b in bars:
    axes[1].text(b.get_x()+b.get_width()/2, b.get_height()+0.3,
                 f'{b.get_height():.1f}%', ha='center',
                 color=TEXT, fontsize=10, fontweight='bold')
style(axes[1], 'Attrition by Business Travel', ylabel='Attrition %')
axes[1].axhline(rate, color='#475569', lw=1.2, linestyle='--')

# Years since promotion
promo_grp = df.copy()
promo_grp['promo_bucket'] = pd.cut(
    df['years_since_promotion'], bins=[0,1,3,5,10,15],
    labels=['0-1 yr','1-3 yr','3-5 yr','5-10 yr','10+ yr'])
pb = promo_grp.groupby('promo_bucket', observed=True)['attrition'].mean()*100
bars = axes[2].bar(range(len(pb)), pb.values,
                   color=C[:len(pb)], alpha=0.85, zorder=3)
axes[2].set_xticks(range(len(pb)))
axes[2].set_xticklabels(pb.index, color=TEXT, fontsize=8.5)
for b in bars:
    axes[2].text(b.get_x()+b.get_width()/2, b.get_height()+0.3,
                 f'{b.get_height():.1f}%', ha='center',
                 color=TEXT, fontsize=9, fontweight='bold')
style(axes[2], 'Attrition by Years Since Promotion', ylabel='Attrition %')

fig.suptitle('Attrition Drivers — Overtime, Travel & Promotion',
             color=TEXT, fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('../outputs/02_drivers.png', dpi=150,
            bbox_inches='tight', facecolor=BG)
plt.close()
print("✅ Chart 2 saved")

# ══════════════════════════════════════════
# CHART 3 — Tenure & Income Heatmap
# ══════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)

# Tenure buckets
df['tenure_bucket'] = pd.cut(df['tenure_years'],
    bins=[0,2,5,10,15,20,35],
    labels=['0-2','2-5','5-10','10-15','15-20','20+'])
ten = df.groupby('tenure_bucket', observed=True)['attrition'].mean()*100
colors_t = [RED if v > rate else GRN for v in ten.values]
bars = axes[0].bar(range(len(ten)), ten.values,
                   color=colors_t, alpha=0.85, zorder=3)
axes[0].set_xticks(range(len(ten)))
axes[0].set_xticklabels(ten.index, color=TEXT)
for b in bars:
    axes[0].text(b.get_x()+b.get_width()/2, b.get_height()+0.3,
                 f'{b.get_height():.1f}%', ha='center',
                 color=TEXT, fontsize=9, fontweight='bold')
axes[0].axhline(rate, color='#475569', lw=1.2, linestyle='--')
style(axes[0], 'Attrition Rate by Tenure', ylabel='Attrition %')

# Dept × Satisfaction heatmap
pivot = df.groupby(['department','job_satisfaction'])['attrition'].mean()*100
pivot = pivot.unstack().fillna(0)
ax = axes[1]
ax.set_facecolor(CARD)
im = ax.imshow(pivot.values, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=40)
ax.set_xticks(range(4))
ax.set_xticklabels(['Low','Medium','High','Very High'], color=TEXT, fontsize=9)
ax.set_yticks(range(len(pivot.index)))
ax.set_yticklabels(pivot.index, color=TEXT, fontsize=9)
for i in range(len(pivot.index)):
    for j in range(4):
        ax.text(j, i, f'{pivot.values[i,j]:.0f}%',
                ha='center', va='center',
                color='black', fontsize=8.5, fontweight='bold')
cbar = plt.colorbar(im, ax=ax)
cbar.ax.tick_params(colors=MUTED)
cbar.set_label('Attrition %', color=MUTED, fontsize=9)
ax.set_title('Attrition Heatmap — Dept × Job Satisfaction',
             color=TEXT, fontsize=11, fontweight='bold', pad=10)
ax.spines[['top','right','left','bottom']].set_visible(False)

fig.suptitle('Tenure & Satisfaction Impact on Attrition',
             color=TEXT, fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('../outputs/03_tenure_heatmap.png', dpi=150,
            bbox_inches='tight', facecolor=BG)
plt.close()
print("✅ Chart 3 saved")

# ══════════════════════════════════════════
# CHART 4 — Risk Score by Role (top 15)
# ══════════════════════════════════════════
fig, ax = plt.subplots(figsize=(12, 6), facecolor=BG)
role_rate = df.groupby('job_role')['attrition'].mean()*100
role_rate = role_rate.sort_values(ascending=True)
colors_r  = [RED if v > rate else GRN for v in role_rate.values]
bars = ax.barh(role_rate.index, role_rate.values,
               color=colors_r, alpha=0.85, zorder=3)
for b in bars:
    ax.text(b.get_width()+0.2, b.get_y()+b.get_height()/2,
            f'{b.get_width():.1f}%', va='center',
            color=MUTED, fontsize=8.5)
ax.axvline(rate, color='#475569', lw=1.5, linestyle='--')
ax.text(rate+0.2, -0.8, f'Avg {rate:.1f}%', color=MUTED, fontsize=8.5)
style(ax, 'Attrition Risk by Job Role', xlabel='Attrition %')
ax.tick_params(axis='y', colors=TEXT)
plt.tight_layout()
plt.savefig('../outputs/04_role_risk.png', dpi=150,
            bbox_inches='tight', facecolor=BG)
plt.close()
print("✅ Chart 4 saved")

print("\n🎉 All 4 EDA charts saved to outputs/")
