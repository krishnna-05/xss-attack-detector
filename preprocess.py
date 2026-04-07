import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import re
import os

# ── Output directory ────────────────────────────────────────────────────────
os.makedirs("outputs", exist_ok=True)

# ── 1. Load Data ─────────────────────────────────────────────────────────────
print("=" * 60)
print("  XSS Detection - Exploratory Data Analysis")
print("=" * 60)

df = pd.read_csv("XSS_dataset.csv")
df = df.rename(columns={"Unnamed: 0": "id", "Sentence": "payload", "Label": "label"})

print(f"\n[INFO] Dataset shape : {df.shape}")
print(f"[INFO] Columns       : {df.columns.tolist()}")
print(f"\n[INFO] Label distribution:")
vc = df['label'].value_counts()
for label, count in vc.items():
    name = "XSS (malicious)" if label == 1 else "Benign"
    print(f"         Label {label} - {name}: {count} ({count/len(df)*100:.1f}%)")

print(f"\n[INFO] Null values:\n{df.isnull().sum()}")

# ── 2. Feature Engineering ────────────────────────────────────────────────────
print("\n[INFO] Engineering features from payload strings...")

def extract_features(text):
    """Extract hand-crafted features from raw HTML/JS payload."""
    text = str(text)
    features = {}

    # Length-based
    features['length']            = len(text)
    features['num_spaces']        = text.count(' ')
    features['num_special_chars'] = len(re.findall(r'[^\w\s]', text))

    # HTML tag features
    features['num_tags']          = len(re.findall(r'<[^>]+>', text))
    features['num_script_tags']   = len(re.findall(r'<script', text, re.I))
    features['has_script_tag']    = int(bool(re.search(r'<script', text, re.I)))

    # Event handler features (key XSS vector)
    event_handlers = re.findall(r'\bon\w+\s*=', text, re.I)
    features['num_event_handlers']= len(event_handlers)
    features['has_event_handler'] = int(len(event_handlers) > 0)

    # JavaScript function features
    features['has_alert']         = int(bool(re.search(r'\balert\s*\(', text, re.I)))
    features['has_eval']          = int(bool(re.search(r'\beval\s*\(', text, re.I)))
    features['has_document']      = int(bool(re.search(r'\bdocument\b', text, re.I)))
    features['has_window']        = int(bool(re.search(r'\bwindow\b', text, re.I)))
    features['has_cookie']        = int(bool(re.search(r'\bcookie\b', text, re.I)))
    features['has_location']      = int(bool(re.search(r'\blocation\b', text, re.I)))
    features['has_src']           = int(bool(re.search(r'\bsrc\s*=', text, re.I)))

    # Encoding / obfuscation features
    features['has_hex_encoding']  = int(bool(re.search(r'&#x[0-9a-f]+;', text, re.I)))
    features['has_decimal_enc']   = int(bool(re.search(r'&#\d+;', text)))
    features['has_url_encoding']  = int(bool(re.search(r'%[0-9a-f]{2}', text, re.I)))
    features['has_base64']        = int(bool(re.search(r'base64', text, re.I)))
    features['has_javascript_uri']= int(bool(re.search(r'javascript\s*:', text, re.I)))
    features['has_vbscript']      = int(bool(re.search(r'vbscript\s*:', text, re.I)))

    # Bracket / parenthesis counts
    features['num_open_paren']    = text.count('(')
    features['num_close_paren']   = text.count(')')
    features['num_single_quotes'] = text.count("'")
    features['num_double_quotes'] = text.count('"')
    features['num_semicolons']    = text.count(';')

    # Suspicious keywords
    keywords = ['xss', 'iframe', 'svg', 'img', 'body', 'form', 'input',
                'autofocus', 'onfocus', 'onload', 'onerror', 'expression',
                'fromcharcode', 'confirm', 'prompt']
    for kw in keywords:
        features[f'has_{kw}'] = int(kw in text.lower())

    return features

features_list = df['payload'].apply(extract_features)
feature_df = pd.DataFrame(features_list.tolist())
df_full = pd.concat([df.reset_index(drop=True), feature_df], axis=1)

print(f"[INFO] Total features engineered: {len(feature_df.columns)}")
print(f"[INFO] Feature columns: {feature_df.columns.tolist()}")

# ── 3. Statistical Summary by Label ──────────────────────────────────────────
print("\n[INFO] Mean feature values by label (0=Benign, 1=XSS):")
numeric_cols = feature_df.columns.tolist()
summary = df_full.groupby('label')[numeric_cols].mean().round(3)
print(summary.T.to_string())

# ── 4. Save processed dataset ─────────────────────────────────────────────────
df_full.to_csv("outputs/processed_dataset.csv", index=False)
print("\n[INFO] Processed dataset saved → outputs/processed_dataset.csv")

# ── 5. Visualizations ─────────────────────────────────────────────────────────
plt.rcParams.update({'font.size': 11, 'figure.dpi': 120})
colors = ['#4C72B0', '#DD8452']  # blue=benign, orange=XSS

# --- Fig 1: Class Distribution ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Bar chart
vc_vals = df['label'].value_counts().sort_index()
bars = axes[0].bar(['Benign (0)', 'XSS (1)'], vc_vals.values, color=colors, edgecolor='black', width=0.5)
axes[0].set_title('Class Distribution', fontweight='bold')
axes[0].set_ylabel('Number of Samples')
for bar, val in zip(bars, vc_vals.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                 str(val), ha='center', fontweight='bold')

# Pie chart
axes[1].pie(vc_vals.values, labels=['Benign', 'XSS'],
            colors=colors, autopct='%1.1f%%', startangle=90,
            wedgeprops={'edgecolor': 'black'})
axes[1].set_title('Class Proportion', fontweight='bold')

plt.suptitle('Dataset Class Distribution', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("outputs/fig1_class_distribution.png", bbox_inches='tight')
plt.close()
print("[INFO] Saved → outputs/fig1_class_distribution.png")

# --- Fig 2: Payload Length Distribution ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for label, color, name in zip([0, 1], colors, ['Benign', 'XSS']):
    subset = df_full[df_full['label'] == label]['length']
    axes[0].hist(subset, bins=60, alpha=0.6, color=color, label=name, edgecolor='white')
    axes[1].boxplot([subset.values], positions=[label],
                    patch_artist=True,
                    boxprops=dict(facecolor=color, alpha=0.6))

axes[0].set_title('Payload Length Distribution (Histogram)', fontweight='bold')
axes[0].set_xlabel('Payload Length (characters)')
axes[0].set_ylabel('Count')
axes[0].legend()

axes[1].set_title('Payload Length Distribution (Boxplot)', fontweight='bold')
axes[1].set_xticks([0, 1])
axes[1].set_xticklabels(['Benign', 'XSS'])
axes[1].set_ylabel('Payload Length (characters)')

plt.suptitle('Payload Length Analysis', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("outputs/fig2_payload_length.png", bbox_inches='tight')
plt.close()
print("[INFO] Saved → outputs/fig2_payload_length.png")

# --- Fig 3: Key Feature Comparison (Benign vs XSS) ---
key_features = ['num_event_handlers', 'has_script_tag', 'has_alert',
                 'has_eval', 'has_javascript_uri', 'has_cookie',
                 'num_script_tags', 'has_base64', 'has_hex_encoding',
                 'has_autofocus', 'has_onerror', 'has_onload']

means_benign = df_full[df_full['label']==0][key_features].mean()
means_xss    = df_full[df_full['label']==1][key_features].mean()

x = np.arange(len(key_features))
width = 0.35

fig, ax = plt.subplots(figsize=(14, 6))
ax.bar(x - width/2, means_benign, width, label='Benign', color=colors[0], edgecolor='black')
ax.bar(x + width/2, means_xss,    width, label='XSS',    color=colors[1], edgecolor='black')

ax.set_xticks(x)
ax.set_xticklabels([f.replace('has_','').replace('num_','#') for f in key_features],
                   rotation=35, ha='right')
ax.set_ylabel('Mean Value')
ax.set_title('Key XSS Indicator Features: Benign vs XSS (Mean)', fontweight='bold')
ax.legend()
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/fig3_feature_comparison.png", bbox_inches='tight')
plt.close()
print("[INFO] Saved → outputs/fig3_feature_comparison.png")

# --- Fig 4: Correlation Heatmap (selected features) ---
selected = ['length', 'num_tags', 'num_event_handlers', 'has_alert',
            'has_eval', 'has_javascript_uri', 'num_special_chars',
            'has_script_tag', 'has_cookie', 'has_base64', 'label']
corr = df_full[selected].corr()

fig, ax = plt.subplots(figsize=(11, 9))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, ax=ax, linewidths=0.5, annot_kws={'size': 9})
ax.set_title('Feature Correlation Heatmap', fontweight='bold', fontsize=13)
plt.tight_layout()
plt.savefig("outputs/fig4_correlation_heatmap.png", bbox_inches='tight')
plt.close()
print("[INFO] Saved → outputs/fig4_correlation_heatmap.png")

print("\n[DONE] EDA & Preprocessing complete.")
print("       Run 02_anomaly_detection.py next.")