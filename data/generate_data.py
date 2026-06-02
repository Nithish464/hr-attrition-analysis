"""
generate_data.py
Generates a realistic HR employee attrition dataset (IBM-style).
5,000 employees across departments, roles, demographics.
"""

import pandas as pd
import numpy as np

np.random.seed(42)
N = 5000

departments  = ['Engineering','Sales','HR','Finance','Marketing','Operations','R&D']
roles        = {
    'Engineering': ['Software Engineer','Senior Engineer','Tech Lead','Engineering Manager'],
    'Sales'      : ['Sales Rep','Senior Sales Rep','Sales Manager','Regional Manager'],
    'HR'         : ['HR Executive','HR Manager','Talent Acquisition','HR Business Partner'],
    'Finance'    : ['Financial Analyst','Senior Analyst','Finance Manager','CFO Staff'],
    'Marketing'  : ['Marketing Executive','Content Lead','Brand Manager','Marketing Head'],
    'Operations' : ['Ops Executive','Ops Lead','Ops Manager','VP Operations'],
    'R&D'        : ['Research Analyst','Senior Researcher','R&D Lead','R&D Manager'],
}
education    = ['Below College','College','Bachelor','Master','Doctor']
satisfaction = [1,2,3,4]  # Low → Very High
travel       = ['Non-Travel','Travel_Rarely','Travel_Frequently']

dept_arr     = np.random.choice(departments, N, p=[0.25,0.20,0.10,0.12,0.13,0.12,0.08])
role_arr     = [np.random.choice(roles[d]) for d in dept_arr]
age          = np.random.randint(22, 60, N)
gender       = np.random.choice(['Male','Female'], N, p=[0.60,0.40])
edu          = np.random.choice(education, N, p=[0.05,0.15,0.40,0.30,0.10])
tenure       = np.clip(np.random.exponential(scale=7, size=N).astype(int), 0, 35)
monthly_income = np.round(
    30000 + tenure * 2500 + np.random.normal(0, 8000, N) +
    (dept_arr == 'Engineering').astype(int) * 15000 +
    (dept_arr == 'R&D').astype(int) * 12000, -2
).clip(15000, 250000)

job_sat      = np.random.choice(satisfaction, N, p=[0.12,0.20,0.38,0.30])
env_sat      = np.random.choice(satisfaction, N, p=[0.10,0.18,0.40,0.32])
work_life    = np.random.choice(satisfaction, N, p=[0.08,0.22,0.42,0.28])
perf_rating  = np.random.choice([3,4], N, p=[0.85,0.15])
overtime     = np.random.choice(['Yes','No'], N, p=[0.28,0.72])
bus_travel   = np.random.choice(travel, N, p=[0.30,0.50,0.20])
num_companies= np.random.randint(1, 10, N)
last_promo   = np.random.randint(0, 10, N)
dist_home    = np.random.randint(1, 30, N)
training_last= np.random.randint(0, 6, N)
stock_option = np.random.choice([0,1,2,3], N, p=[0.40,0.35,0.18,0.07])

# Attrition probability model
churn_score = (
    - 0.04 * job_sat
    - 0.03 * env_sat
    - 0.03 * work_life
    - 0.008 * tenure
    + 0.06 * (overtime == 'Yes').astype(int)
    + 0.04 * (bus_travel == 'Travel_Frequently').astype(int)
    + 0.02 * (bus_travel == 'Travel_Rarely').astype(int)
    - 0.003 * (monthly_income / 10000)
    + 0.015 * num_companies
    + 0.01 * dist_home / 10
    + 0.02 * last_promo / 3
    - 0.015 * stock_option
    + 0.02 * (age < 28).astype(int)
)
attrition_prob = 1 / (1 + np.exp(-churn_score * 4))
attrition_prob = np.clip(attrition_prob, 0.04, 0.75)
attrition      = (np.random.rand(N) < attrition_prob).astype(int)

df = pd.DataFrame({
    'employee_id'          : [f'EMP{str(i).zfill(5)}' for i in range(N)],
    'age'                  : age,
    'gender'               : gender,
    'department'           : dept_arr,
    'job_role'             : role_arr,
    'education'            : edu,
    'tenure_years'         : tenure,
    'monthly_income'       : monthly_income.astype(int),
    'job_satisfaction'     : job_sat,
    'environment_satisfaction': env_sat,
    'work_life_balance'    : work_life,
    'performance_rating'   : perf_rating,
    'overtime'             : overtime,
    'business_travel'      : bus_travel,
    'num_companies_worked' : num_companies,
    'years_since_promotion': last_promo,
    'distance_from_home'   : dist_home,
    'training_last_year'   : training_last,
    'stock_option_level'   : stock_option,
    'attrition'            : attrition,
})

df.to_csv('hr_data.csv', index=False)
rate = attrition.mean() * 100
print(f"✅ HR Dataset: {len(df):,} employees | Attrition rate: {rate:.1f}%")
