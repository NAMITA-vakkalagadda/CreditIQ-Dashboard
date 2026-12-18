import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    precision_score, recall_score, f1_score, roc_curve
)

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

try:
    from sklearn.frozen import FrozenEstimator
    HAS_FROZEN = True
except ImportError:
    HAS_FROZEN = False

plt.rcParams.update({
    'figure.dpi': 150, 'savefig.dpi': 300, 'font.family': 'sans-serif',
    'font.size': 11, 'axes.titlesize': 13, 'axes.titleweight': 'bold',
    'axes.labelsize': 11, 'axes.labelweight': 'bold',
    'axes.spines.top': False, 'axes.spines.right': False
})
sns.set_theme(style="whitegrid", font_scale=1.05)

df = pd.read_csv("cleaned_loans.csv")
df['term'] = df['term'].str.strip()
grade_order = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
print(f"Loaded {len(df):,} loans.")

# 1. Chart 1: Grade Volume vs Default Rate
fig, ax1 = plt.subplots(figsize=(10, 6))
grade_stats = df.groupby('grade').agg(count=('default', 'count'), default_rate=('default', 'mean')).reindex(grade_order).reset_index()
bars = ax1.bar(grade_stats['grade'], grade_stats['count'], color='#345995', alpha=0.85, width=0.55)
ax1.set_xlabel('Lender Assigned Loan Grade', fontweight='bold')
ax1.set_ylabel('Number of Loans Issued', fontweight='bold', color='#345995')
ax1.set_ylim(0, grade_stats['count'].max() * 1.18)
ax1.grid(False)
for bar in bars:
    h = bar.get_height()
    ax1.annotate(f"{int(h):,}", (bar.get_x() + bar.get_width()/2, h), ha='center', va='bottom', fontsize=10, fontweight='bold', color='#1f3a60', xytext=(0, 4), textcoords='offset points')

ax2 = ax1.twinx()
ax2.spines['top'].set_visible(False)
ax2.plot(grade_stats['grade'], grade_stats['default_rate'] * 100, color='#d9381e', marker='o', linewidth=3, markersize=9)
ax2.set_ylabel('Observed Default Rate (%)', fontweight='bold', color='#d9381e')
ax2.set_ylim(0, 70)
ax2.grid(True, linestyle='--', alpha=0.5)
for i, rate in enumerate(grade_stats['default_rate'] * 100):
    ax2.annotate(f"{rate:.1f}%", (i, rate), ha='center', va='bottom', fontsize=10.5, fontweight='bold', color='#d9381e', xytext=(0, 8), textcoords='offset points',
                 bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='#d9381e', alpha=0.95))
plt.title('Loan Volume and Observed Default Rate Across Lender Grades (n = 104,496)', pad=16)
fig.tight_layout()
plt.savefig("01_grade_volume_and_default.png", dpi=300)
plt.close()

# 2. Chart 2: Pricing & FICO
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
sns.boxplot(data=df, x='grade', y='int_rate', order=grade_order, palette='Blues', showfliers=False, showmeans=True,
            meanprops={"marker":"D", "markerfacecolor":"white", "markeredgecolor":"black", "markersize":"6"}, ax=ax1)
ax1.set_title('A. Interest Rate Pricing by Grade')
ax1.set_ylabel('Interest Rate (%)')

sns.boxplot(data=df, x='grade', y='fico_avg', order=grade_order, palette='Greens', showfliers=False, showmeans=True,
            meanprops={"marker":"D", "markerfacecolor":"white", "markeredgecolor":"black", "markersize":"6"}, ax=ax2)
ax2.set_title('B. Borrower FICO Score by Grade')
ax2.set_ylabel('Average FICO Score')
plt.tight_layout()
plt.savefig("02_pricing_and_fico_by_grade.png", dpi=300)
plt.close()

# 3. Chart 3: Purpose & Correlations
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5))
purpose_dr = df.groupby('purpose')['default'].mean().sort_values(ascending=True).reset_index()
purpose_dr['purpose_clean'] = purpose_dr['purpose'].str.replace('_', ' ').str.title()
bars = ax1.barh(purpose_dr['purpose_clean'], purpose_dr['default'] * 100, color='#b83b2b', alpha=0.88, height=0.65)
ax1.set_title('A. Default Rate by Loan Purpose (%)')
ax1.set_xlabel('Default Rate (%)')
ax1.set_xlim(0, 35)
for bar in bars:
    w = bar.get_width()
    ax1.annotate(f"{w:.1f}%", (w + 0.5, bar.get_y() + bar.get_height()/2), va='center', fontsize=10, fontweight='bold')

corr_cols = ['loan_amnt', 'int_rate', 'annual_inc', 'dti', 'fico_avg', 'revol_util', 'loan_to_income', 'credit_history_years', 'default']
corr_labels = ['Loan Amt', 'Int Rate', 'Income', 'DTI', 'FICO', 'Revol Util', 'Loan/Inc', 'Credit Age', 'Default']
corr_mat = df[corr_cols].corr()
mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
sns.heatmap(corr_mat, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-0.5, vmax=0.5,
            xticklabels=corr_labels, yticklabels=corr_labels, linewidths=0.8, cbar_kws={"shrink": 0.8}, ax=ax2)
ax2.set_title('B. Feature Correlation Matrix')
plt.tight_layout()
plt.savefig("03_purpose_and_correlations.png", dpi=300)
plt.close()

# 4. Chart 4: PCA
pca_features = ['loan_amnt', 'installment', 'annual_inc', 'dti', 'fico_avg', 'delinq_2yrs', 'inq_last_6mths', 'revol_bal', 'revol_util', 'loan_to_income', 'installment_income_ratio', 'credit_history_years']
X_pca_raw = df[pca_features].copy()
X_pca_raw['dti'] = X_pca_raw['dti'].clip(upper=60)
X_pca_raw['annual_inc'] = X_pca_raw['annual_inc'].clip(upper=np.percentile(X_pca_raw['annual_inc'].dropna(), 99))
X_scaled = StandardScaler().fit_transform(SimpleImputer(strategy='median').fit_transform(X_pca_raw))
pca = PCA()
X_pca = pca.fit_transform(X_scaled)
exp_var = pca.explained_variance_ratio_ * 100
cum_var = np.cumsum(exp_var)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
pcs = [f"PC{i+1}" for i in range(len(exp_var))]
ax1.bar(pcs, exp_var, color='#345995', alpha=0.85, label='Individual Variance (%)')
ax1.plot(pcs, cum_var, color='#d9381e', marker='o', linewidth=2.5, markersize=7, label='Cumulative Variance (%)')
ax1.axhline(80, color='#2ecc71', linestyle='--', linewidth=1.5, label='80% Variance Target (PC6)')
ax1.set_ylim(0, 112)
ax1.set_title('A. PCA Variance Explained (Scree Plot)')
ax1.set_ylabel('Variance Explained (%)')
ax1.tick_params(axis='x', rotation=45)
ax1.legend(loc='center right', frameon=True)

pca_df = pd.DataFrame({'PC1': X_pca[:, 0], 'PC2': X_pca[:, 1], 'grade': df['grade']})
centroids = pca_df.groupby('grade').agg(
    pc1_mean=('PC1', 'mean'), pc2_mean=('PC2', 'mean'),
    pc1_iqr=('PC1', lambda x: (x.quantile(0.75) - x.quantile(0.25))/2),
    pc2_iqr=('PC2', lambda x: (x.quantile(0.75) - x.quantile(0.25))/2)
).reindex(grade_order).reset_index()
palette = sns.color_palette("viridis", len(grade_order))
sample_bg = pca_df.sample(5000, random_state=42)
ax2.scatter(sample_bg['PC1'], sample_bg['PC2'], color='#cccccc', alpha=0.18, s=10)
for idx, row in centroids.iterrows():
    ax2.errorbar(row['pc1_mean'], row['pc2_mean'], xerr=row['pc1_iqr']*0.35, yerr=row['pc2_iqr']*0.35,
                 fmt='o', markersize=12, color=palette[idx], ecolor=palette[idx], elinewidth=2, capsize=4, zorder=5)
    offset_y = 8 if idx % 2 == 0 else -16
    ax2.annotate(f"Grade {row['grade']}", (row['pc1_mean'], row['pc2_mean']), xytext=(8, offset_y), textcoords='offset points',
                 fontsize=10.5, fontweight='bold', bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor=palette[idx], lw=1.5), zorder=6)
ax2.set_xlim(-1.8, 2.2)
ax2.set_ylim(-1.8, 1.8)
ax2.set_title('B. Grade Trajectory in Principal Component Space')
ax2.set_xlabel(f"PC1 ({exp_var[0]:.1f}% Var): Loan Size & Payment Burden ->")
ax2.set_ylabel(f"PC2 ({exp_var[1]:.1f}% Var): Higher DTI & Lower Income ->")
plt.tight_layout()
plt.savefig("04_pca_clear_analysis.png", dpi=300)
plt.close()

# 5. ML Models & Financial Modeling
train_df = df[df['issue_d'].isin(['2015-10-01', '2015-11-01'])].copy()
dec_df = df[df['issue_d'] == '2015-12-01'].copy()
val_df, test_df = train_test_split(dec_df, test_size=0.50, stratify=dec_df['default'], random_state=42)
y_train, y_val, y_test = train_df['default'].values, val_df['default'].values, test_df['default'].values

num_features = ['annual_inc', 'dti', 'loan_amnt', 'installment', 'fico_avg', 'delinq_2yrs', 'inq_last_6mths', 'revol_util', 'revol_bal', 'loan_to_income', 'installment_income_ratio', 'credit_history_years']
cat_base = ['term', 'purpose', 'home_ownership', 'emp_length']
cat_grade = cat_base + ['grade']

def train_calibrated_pipeline(num_cols, cat_cols, estimator, model_name):
    transformers = []
    if num_cols:
        transformers.append(('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), num_cols))
    if cat_cols:
        transformers.append(('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(drop='first', handle_unknown='ignore'))]), cat_cols))
    prep = ColumnTransformer(transformers)
    base_pipe = Pipeline([('prep', prep), ('clf', estimator)])
    base_pipe.fit(train_df[num_cols + cat_cols], y_train)
    cal_pipe = CalibratedClassifierCV(FrozenEstimator(base_pipe), method='sigmoid') if HAS_FROZEN else CalibratedClassifierCV(base_pipe, method='sigmoid', cv='prefit')
    cal_pipe.fit(val_df[num_cols + cat_cols], y_val)
    p_val = cal_pipe.predict_proba(val_df[num_cols + cat_cols])[:, 1]
    p_test = cal_pipe.predict_proba(test_df[num_cols + cat_cols])[:, 1]
    thresholds = np.linspace(0.12, 0.55, 44)
    best_t = thresholds[np.argmax([f1_score(y_val, p_val >= t) for t in thresholds])]
    preds = (p_test >= best_t).astype(int)
    fpr, tpr, _ = roc_curve(y_test, p_test)
    metrics = {
        'Model': model_name, 'ROC_AUC': roc_auc_score(y_test, p_test), 'PR_AUC': average_precision_score(y_test, p_test),
        'Brier_Score': brier_score_loss(y_test, p_test), 'KS_Stat': np.max(tpr - fpr),
        'Precision': precision_score(y_test, preds), 'Recall': recall_score(y_test, preds), 'F1_Score': f1_score(y_test, preds), 'Threshold': best_t
    }
    return cal_pipe, p_val, p_test, metrics

m1_cal, p_val_m1, p_test_m1, met_m1 = train_calibrated_pipeline(num_features, cat_base, LogisticRegression(max_iter=1000), "M1: Borrower Only (Logit)")
m2_cal, p_val_m2, p_test_m2, met_m2 = train_calibrated_pipeline(num_features, cat_grade, LogisticRegression(max_iter=1000), "M2: Borrower + Grade (Logit)")
m3_cal, p_val_m3, p_test_m3, met_m3 = train_calibrated_pipeline([], ['grade'], LogisticRegression(max_iter=1000), "M3: Lender Grade Only (Logit)")
dt_cal, p_val_dt, p_test_dt, met_dt = train_calibrated_pipeline(num_features, cat_grade, DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, random_state=42), "DT: Decision Tree (Depth=6)")
rf_cal, p_val_rf, p_test_rf, met_rf = train_calibrated_pipeline(num_features, cat_grade, RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=20, random_state=42, n_jobs=-1), "M4a: Random Forest (+ Grade)")
gb_cal, p_val_gb, p_test_gb, met_gb = train_calibrated_pipeline(num_features, cat_grade, GradientBoostingClassifier(n_estimators=150, max_depth=4, learning_rate=0.08, random_state=42), "M4b: Gradient Boosting (+ Grade)")
indep_cal, p_val_indep, p_test_indep, met_indep = train_calibrated_pipeline(num_features, cat_base, GradientBoostingClassifier(n_estimators=150, max_depth=4, learning_rate=0.08, random_state=42), "AI-Indep: Gradient Boosting (No Grade)")

model_comp = pd.DataFrame([met_m3, met_m1, met_dt, met_m2, met_rf, met_gb, met_indep])
print("\n=== ML MODEL COMPARISON ===")
print(model_comp.round(4).to_string(index=False))

joblib.dump(m1_cal, "m1_borrower_only.pkl")
joblib.dump(m2_cal, "m2_borrower_plus_grade.pkl")
joblib.dump(m3_cal, "m3_grade_only.pkl")
joblib.dump(gb_cal, "m4_gradient_boosting.pkl")
joblib.dump(indep_cal, "ai_independent_scorer.pkl")

grade_shares = train_df['grade'].value_counts(normalize=True).reindex(grade_order).values
pd_cutoffs = np.quantile(p_val_indep, np.cumsum(grade_shares)[:-1])
test_df['ai_pd_indep'] = p_test_indep
test_df['ai_grade'] = [grade_order[i] for i in np.digitize(p_test_indep, pd_cutoffs)]

ai_grade_perf = test_df.groupby('ai_grade').agg(
    loans=('default', 'count'), observed_default_rate=('default', 'mean'),
    avg_ai_pd=('ai_pd_indep', 'mean'), avg_fico=('fico_avg', 'mean'), avg_dti=('dti', 'mean')
).reindex(grade_order).reset_index()

perm = permutation_importance(gb_cal, test_df[num_features + cat_grade], y_test, n_repeats=5, scoring='roc_auc', random_state=42, n_jobs=-1)
feat_imp_df = pd.DataFrame({'Feature': num_features + cat_grade, 'AUC_Drop_Importance': perm.importances_mean}).sort_values('AUC_Drop_Importance', ascending=False)

train_def = train_df[train_df['default'] == 1]
lgd_map = train_def.groupby('grade')['realized_lgd'].mean().to_dict()
overall_lgd = train_def['realized_lgd'].mean()

test_df['pd_m1'], test_df['pd_m2'], test_df['pd_m3'], test_df['pd_m4'] = p_test_m1, p_test_m2, p_test_m3, p_test_gb
test_df['expected_lgd'] = test_df['grade'].map(lgd_map).fillna(overall_lgd)
test_df['net_cash_profit_proxy'] = test_df['total_pymnt'] - test_df['loan_amnt']

for m in ['m1', 'm2', 'm3', 'm4']:
    test_df[f'ecl_{m}_base'] = test_df[f'pd_{m}'] * test_df['expected_lgd'] * test_df['ead_proxy']
    test_df[f'ecl_{m}_mod'] = np.minimum(test_df[f'pd_{m}'] * 1.25, 1.0) * test_df['expected_lgd'] * test_df['ead_proxy']
    test_df[f'ecl_{m}_sev'] = np.minimum(test_df[f'pd_{m}'] * 1.50, 1.0) * test_df['expected_lgd'] * test_df['ead_proxy']

ecl_summary = test_df.groupby('grade').agg(
    loans=('default', 'count'), total_ead=('ead_proxy', 'sum'), realized_loss=('realized_loss', 'sum'),
    ecl_m1_borrower=('ecl_m1_base', 'sum'), ecl_m2_plus_grade=('ecl_m2_base', 'sum'),
    ecl_m3_grade_only=('ecl_m3_base', 'sum'), ecl_m4_gb=('ecl_m4_base', 'sum'),
    ecl_m4_moderate_stress=('ecl_m4_mod', 'sum'), ecl_m4_severe_stress=('ecl_m4_sev', 'sum'),
    net_cash_profit_proxy=('net_cash_profit_proxy', 'sum')
).reindex(grade_order).reset_index()

grade_summary = df.groupby('grade').agg(
    total_loans=('default', 'count'), defaults=('default', 'sum'), default_rate=('default', 'mean'),
    avg_int_rate=('int_rate', 'mean'), avg_fico=('fico_avg', 'mean'), avg_dti=('dti', 'mean'),
    avg_loan_amnt=('loan_amnt', 'mean'), avg_lgd_defaulters=('realized_lgd', lambda x: x[df.loc[x.index, 'default'] == 1].mean())
).reindex(grade_order).reset_index()

grade_summary.to_csv("grade_analysis.csv", index=False)
model_comp.to_csv("model_comparison.csv", index=False)
ecl_summary.to_csv("ecl_analysis.csv", index=False)
ai_grade_perf.to_csv("ai_grade_analysis.csv", index=False)
feat_imp_df.to_csv("feature_importance.csv", index=False)
joblib.dump({'lgd_map': lgd_map, 'overall_lgd': overall_lgd, 'ai_cutoffs': pd_cutoffs}, "financial_params.pkl")

fig, axes = plt.subplots(2, 2, figsize=(15, 11))
for probs, label, col in [
    (p_test_m3, f"M3: Grade Only (AUC = {met_m3['ROC_AUC']:.3f})", "#7f8c8d"),
    (p_test_m1, f"M1: Borrower Only (AUC = {met_m1['ROC_AUC']:.3f})", "#e67e22"),
    (p_test_m2, f"M2: Borrower + Grade (AUC = {met_m2['ROC_AUC']:.3f})", "#2980b9"),
    (p_test_gb, f"M4: Gradient Boosting (AUC = {met_gb['ROC_AUC']:.3f})", "#27ae60")
]:
    fpr, tpr, _ = roc_curve(y_test, probs)
    axes[0, 0].plot(fpr, tpr, label=label, lw=2.3, color=col)
axes[0, 0].plot([0, 1], [0, 1], 'k--', lw=1)
axes[0, 0].set_title("A. Out-of-Time ROC Discrimination (H2)")
axes[0, 0].set_xlabel("False Positive Rate")
axes[0, 0].set_ylabel("True Positive Rate")
axes[0, 0].legend(loc="lower right", frameon=True)

top_fi = feat_imp_df.head(10).iloc[::-1]
axes[0, 1].barh(top_fi['Feature'], top_fi['AUC_Drop_Importance'] * 100, color='#345995', height=0.65)
axes[0, 1].set_title("B. Top 10 Risk Drivers (Permutation Importance %)")
axes[0, 1].set_xlabel("ROC-AUC Drop When Permuted (%)")

x = np.arange(7)
w = 0.36
axes[1, 0].bar(x - w/2, test_df.groupby('grade')['default'].mean().reindex(grade_order).values * 100, width=w, label='Lender Grade (A-G)', color='#345995')
axes[1, 0].bar(x + w/2, ai_grade_perf['observed_default_rate'].values * 100, width=w, label='Independent AI Grade (A-G)', color='#27ae60')
axes[1, 0].set_xticks(x)
axes[1, 0].set_xticklabels(grade_order)
axes[1, 0].set_title("C. Observed Default Rate: Lender vs. AI Grade")
axes[1, 0].set_ylabel("Observed Default Rate (%)")
axes[1, 0].legend(frameon=True)

axes[1, 1].bar(x - w, ecl_summary['realized_loss']/1e6, width=w, label='Realized Loss', color='#c0392b')
axes[1, 1].bar(x, ecl_summary['ecl_m4_gb']/1e6, width=w, label='M4 Base ECL', color='#2980b9')
axes[1, 1].bar(x + w, ecl_summary['ecl_m4_severe_stress']/1e6, width=w, label='M4 Severe Stress (1.5x)', color='#f39c12')
axes[1, 1].set_xticks(x)
axes[1, 1].set_xticklabels(grade_order)
axes[1, 1].set_title("D. Portfolio Expected Loss & Severe Stress ($ Millions)")
axes[1, 1].set_ylabel("Loss ($ Millions)")
axes[1, 1].legend(frameon=True)

plt.tight_layout()
plt.savefig("05_ml_and_financial_results.png", dpi=300)
plt.close()
print("\nDone! All .pkl models, .csv reports, and .png charts saved in this folder.")
