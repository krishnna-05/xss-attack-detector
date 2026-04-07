import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
import os

from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance

os.makedirs("outputs", exist_ok=True)

print("=" * 60)
print("  XSS Detection - Feature Importance Analysis")
print("=" * 60)

# ── 1. Load Data ──────────────────────────────────────────────────────────────
df = pd.read_csv("outputs/processed_dataset.csv")
drop_cols = ['id', 'payload', 'label']
feature_cols = [c for c in df.columns if c not in drop_cols]
X = df[feature_cols].values
y = df['label'].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_benign = X_scaled[y == 0]

contamination = min((y == 1).sum() / len(y), 0.499)

# ── 2. Isolation Forest Feature Importance ────────────────────────────────────
print("\n[INFO] Training Isolation Forest for feature importance...")
iso = IsolationForest(n_estimators=200, contamination=contamination,
                      random_state=42)
iso.fit(X_benign)

# Mean depth of features across trees (lower depth = more important)
# Use a supervised RandomForest as proxy for feature importance
print("[INFO] Training supervised Random Forest as feature importance proxy...")
rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
rf.fit(X_scaled, y)

importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]
feature_names = np.array(feature_cols)

print("\n[INFO] Top 20 most important features:")
for rank, idx in enumerate(indices[:20], 1):
    print(f"  {rank:2d}. {feature_names[idx]:<30s} {importances[idx]:.4f}")

# Save importance table
imp_df = pd.DataFrame({
    'Feature': feature_names[indices],
    'Importance': importances[indices]
})
imp_df.to_csv("outputs/feature_importance.csv", index=False)
print("\n[INFO] Feature importance saved → outputs/feature_importance.csv")

# ── 3. Visualizations ─────────────────────────────────────────────────────────

# --- Fig 11: Top 20 Feature Importance Bar Chart ---
top_n = 20
top_features = feature_names[indices[:top_n]]
top_importance = importances[indices[:top_n]]

fig, ax = plt.subplots(figsize=(12, 8))
palette = plt.cm.RdYlGn(np.linspace(0.8, 0.2, top_n))
bars = ax.barh(range(top_n), top_importance[::-1], color=palette[::-1],
               edgecolor='black', linewidth=0.5)

ax.set_yticks(range(top_n))
ax.set_yticklabels([f.replace('has_','').replace('num_','# ') for f in top_features[::-1]],
                   fontsize=10)
ax.set_xlabel('Feature Importance (Gini)', fontsize=12)
ax.set_title(f'Top {top_n} Most Important Features for XSS Detection', fontsize=13, fontweight='bold')
ax.grid(axis='x', alpha=0.3)

for bar, val in zip(bars, top_importance[::-1]):
    ax.text(val + 0.0005, bar.get_y() + bar.get_height()/2,
            f'{val:.4f}', va='center', fontsize=9)

plt.tight_layout()
plt.savefig("outputs/fig11_feature_importance.png", bbox_inches='tight')
plt.close()
print("[INFO] Saved → outputs/fig11_feature_importance.png")

# --- Fig 12: Feature Groups Summary ---
feature_groups = {
    'Length\nFeatures':   ['length', 'num_spaces', 'num_special_chars'],
    'Tag\nFeatures':      ['num_tags', 'num_script_tags', 'has_script_tag',
                           'has_iframe', 'has_svg', 'has_img'],
    'Event\nHandlers':    ['num_event_handlers', 'has_event_handler',
                           'has_onfocus', 'has_onload', 'has_onerror'],
    'JS\nFunctions':      ['has_alert', 'has_eval', 'has_document',
                           'has_window', 'has_cookie', 'has_location'],
    'Encoding/\nObfusc.': ['has_hex_encoding', 'has_decimal_enc',
                           'has_url_encoding', 'has_base64',
                           'has_javascript_uri', 'has_vbscript'],
    'Syntax\nChars':      ['num_open_paren', 'num_single_quotes',
                           'num_double_quotes', 'num_semicolons'],
}

group_importances = {}
for group, feats in feature_groups.items():
    valid_feats = [f for f in feats if f in feature_cols]
    idxs = [feature_cols.index(f) for f in valid_feats]
    group_importances[group] = importances[idxs].sum()

fig, ax = plt.subplots(figsize=(10, 6))
grp_names = list(group_importances.keys())
grp_vals  = list(group_importances.values())
palette2  = ['#2196F3','#FF9800','#F44336','#4CAF50','#9C27B0','#795548']

bars = ax.bar(grp_names, grp_vals, color=palette2, edgecolor='black', width=0.6)
for bar, val in zip(bars, grp_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
            f'{val:.3f}', ha='center', fontweight='bold', fontsize=10)

ax.set_ylabel('Cumulative Feature Importance', fontsize=12)
ax.set_title('Feature Group Importance for XSS Detection', fontsize=13, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/fig12_feature_group_importance.png", bbox_inches='tight')
plt.close()
print("[INFO] Saved → outputs/fig12_feature_group_importance.png")

# --- Fig 13: Violin plots for top 6 features ---
top6 = feature_names[indices[:6]]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

for i, feat in enumerate(top6):
    feat_idx = feature_cols.index(feat)
    data_benign = df[feat][y == 0]
    data_xss    = df[feat][y == 1]

    combined = pd.DataFrame({
        'value': pd.concat([data_benign, data_xss]),
        'type': ['Benign']*len(data_benign) + ['XSS']*len(data_xss)
    })

    sns.violinplot(data=combined, x='type', y='value',
                   palette=['#4C72B0','#DD8452'], ax=axes[i], inner='box')
    axes[i].set_title(feat.replace('has_','').replace('num_','# '), fontweight='bold')
    axes[i].set_xlabel('')
    axes[i].set_ylabel('Value')
    axes[i].grid(axis='y', alpha=0.3)

plt.suptitle('Top 6 Feature Distributions: Benign vs XSS', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("outputs/fig13_feature_distributions.png", bbox_inches='tight')
plt.close()
print("[INFO] Saved → outputs/fig13_feature_distributions.png")

print("\n[DONE] Feature importance analysis complete.")
print("       All outputs saved in outputs/ directory.")
print("       Run final_report.py or review the outputs folder.")