import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve,
                             precision_recall_curve, average_precision_score,
                             f1_score, precision_score, recall_score)
from sklearn.decomposition import PCA

os.makedirs("outputs", exist_ok=True)

# ── 1. Load processed data ────────────────────────────────────────────────────
print("=" * 60)
print("  XSS Detection - Anomaly Detection Models")
print("=" * 60)

df = pd.read_csv("outputs/processed_dataset.csv")

# Feature columns (drop non-feature cols)
drop_cols = ['id', 'payload', 'label']
feature_cols = [c for c in df.columns if c not in drop_cols]
X = df[feature_cols].values
y = df['label'].values   # 0=Benign, 1=XSS

print(f"\n[INFO] Feature matrix shape : {X.shape}")
print(f"[INFO] Labels - Benign: {(y==0).sum()}, XSS: {(y==1).sum()}")

# ── 2. Scale Features ─────────────────────────────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── 3. Anomaly Detection Setup ────────────────────────────────────────────────
# Train ONLY on benign samples (semi-supervised anomaly detection)
X_benign = X_scaled[y == 0]
X_xss    = X_scaled[y == 1]

print(f"\n[INFO] Training set (benign only): {X_benign.shape[0]} samples")
print(f"[INFO] XSS anomalies (test):        {X_xss.shape[0]} samples")

# Contamination ratio for models that need it (capped at 0.5 per sklearn rules)
contamination = min((y == 1).sum() / len(y), 0.499)
print(f"[INFO] Contamination ratio: {contamination:.4f}")

# ── 4. Define Models ──────────────────────────────────────────────────────────
models = {
    "Isolation Forest": IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
        max_features=1.0
    ),
    "One-Class SVM": OneClassSVM(
        kernel='rbf',
        gamma='scale',
        nu=contamination
    ),
    "Local Outlier Factor": LocalOutlierFactor(
        n_neighbors=20,
        contamination=contamination,
        novelty=True      # novelty=True allows predict on new data
    ),
}

# ── 5. Train & Evaluate ───────────────────────────────────────────────────────
results = {}

for name, model in models.items():
    print(f"\n{'─'*50}")
    print(f"  Training: {name}")
    print(f"{'─'*50}")

    # Train on benign samples only
    model.fit(X_benign)

    # Predict on full dataset
    # scikit-learn convention: -1 = anomaly (XSS), +1 = normal (benign)
    raw_pred = model.predict(X_scaled)
    # Convert to our convention: 1 = XSS, 0 = benign
    y_pred = np.where(raw_pred == -1, 1, 0)

    # Anomaly scores (lower = more anomalous for IF and LOF)
    if hasattr(model, 'score_samples'):
        scores = model.score_samples(X_scaled)
        # Invert so higher score = more anomalous (easier for ROC)
        anomaly_scores = -scores
    else:
        anomaly_scores = None

    # Metrics
    cm  = confusion_matrix(y, y_pred)
    acc = (y == y_pred).mean()
    prec = precision_score(y, y_pred, zero_division=0)
    rec  = recall_score(y, y_pred, zero_division=0)
    f1   = f1_score(y, y_pred, zero_division=0)

    if anomaly_scores is not None:
        auc  = roc_auc_score(y, anomaly_scores)
        ap   = average_precision_score(y, anomaly_scores)
    else:
        auc, ap = None, None

    results[name] = {
        'model':          model,
        'y_pred':         y_pred,
        'anomaly_scores': anomaly_scores,
        'cm':             cm,
        'accuracy':       acc,
        'precision':      prec,
        'recall':         rec,
        'f1':             f1,
        'roc_auc':        auc,
        'avg_precision':  ap,
    }

    print(f"  Accuracy   : {acc:.4f}")
    print(f"  Precision  : {prec:.4f}")
    print(f"  Recall     : {rec:.4f}")
    print(f"  F1 Score   : {f1:.4f}")
    if auc: print(f"  ROC-AUC    : {auc:.4f}")
    if ap:  print(f"  Avg Prec   : {ap:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"  {cm}")
    print(f"\n  Classification Report:")
    print(classification_report(y, y_pred,
          target_names=['Benign (0)', 'XSS (1)']))

# ── 6. Visualizations ─────────────────────────────────────────────────────────
colors = {'Isolation Forest': '#2196F3',
          'One-Class SVM':    '#FF5722',
          'Local Outlier Factor': '#4CAF50'}

# --- Fig 5: Confusion Matrices ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (name, res) in zip(axes, results.items()):
    cm = res['cm']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Benign', 'XSS'],
                yticklabels=['Benign', 'XSS'],
                linewidths=1, cbar=False)
    ax.set_title(f'{name}\nF1={res["f1"]:.3f}  Acc={res["accuracy"]:.3f}',
                 fontweight='bold')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')

plt.suptitle('Confusion Matrices — Anomaly Detection Models', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("outputs/fig5_confusion_matrices.png", bbox_inches='tight')
plt.close()
print("\n[INFO] Saved → outputs/fig5_confusion_matrices.png")

# --- Fig 6: ROC Curves ---
fig, ax = plt.subplots(figsize=(8, 7))
ax.plot([0,1],[0,1],'k--', alpha=0.5, label='Random Classifier')

for name, res in results.items():
    if res['anomaly_scores'] is not None:
        fpr, tpr, _ = roc_curve(y, res['anomaly_scores'])
        ax.plot(fpr, tpr, color=colors[name], lw=2,
                label=f"{name} (AUC={res['roc_auc']:.3f})")

ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves — XSS Anomaly Detection', fontsize=13, fontweight='bold')
ax.legend(loc='lower right', fontsize=11)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/fig6_roc_curves.png", bbox_inches='tight')
plt.close()
print("[INFO] Saved → outputs/fig6_roc_curves.png")

# --- Fig 7: Precision-Recall Curves ---
fig, ax = plt.subplots(figsize=(8, 7))
baseline = y.mean()
ax.axhline(baseline, color='k', linestyle='--', alpha=0.5,
           label=f'Baseline (precision={baseline:.2f})')

for name, res in results.items():
    if res['anomaly_scores'] is not None:
        prec_c, rec_c, _ = precision_recall_curve(y, res['anomaly_scores'])
        ax.plot(rec_c, prec_c, color=colors[name], lw=2,
                label=f"{name} (AP={res['avg_precision']:.3f})")

ax.set_xlabel('Recall', fontsize=12)
ax.set_ylabel('Precision', fontsize=12)
ax.set_title('Precision-Recall Curves', fontsize=13, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/fig7_precision_recall.png", bbox_inches='tight')
plt.close()
print("[INFO] Saved → outputs/fig7_precision_recall.png")

# --- Fig 8: Model Metrics Comparison Bar Chart ---
metric_names = ['accuracy', 'precision', 'recall', 'f1']
model_names  = list(results.keys())

fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(metric_names))
bar_width = 0.25

for i, (mname, res) in enumerate(results.items()):
    vals = [res[m] for m in metric_names]
    bars = ax.bar(x + i * bar_width, vals, bar_width,
                  label=mname, color=list(colors.values())[i],
                  edgecolor='black', alpha=0.85)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005,
                f'{val:.2f}', ha='center', va='bottom', fontsize=8)

ax.set_xticks(x + bar_width)
ax.set_xticklabels(['Accuracy', 'Precision', 'Recall', 'F1 Score'],
                   fontsize=12)
ax.set_ylim(0, 1.1)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Model Performance Comparison', fontsize=13, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/fig8_model_comparison.png", bbox_inches='tight')
plt.close()
print("[INFO] Saved → outputs/fig8_model_comparison.png")

# --- Fig 9: PCA 2D Visualization of Anomaly Scores ---
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

best_model_name = max(results, key=lambda k: results[k]['f1'])
best_scores = results[best_model_name]['anomaly_scores']

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Ground truth
scatter0 = axes[0].scatter(X_pca[:,0], X_pca[:,1], c=y,
                            cmap='coolwarm', alpha=0.4, s=8)
axes[0].set_title('Ground Truth Labels\n(Blue=Benign, Red=XSS)', fontweight='bold')
axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)')
axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)')

# Anomaly score heatmap
if best_scores is not None:
    sc = axes[1].scatter(X_pca[:,0], X_pca[:,1], c=best_scores,
                         cmap='RdYlGn_r', alpha=0.4, s=8)
    plt.colorbar(sc, ax=axes[1], label='Anomaly Score (higher=more anomalous)')
    axes[1].set_title(f'{best_model_name} — Anomaly Scores', fontweight='bold')
    axes[1].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)')
    axes[1].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)')

plt.suptitle('PCA 2D Projection of Dataset', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("outputs/fig9_pca_visualization.png", bbox_inches='tight')
plt.close()
print("[INFO] Saved → outputs/fig9_pca_visualization.png")

# --- Fig 10: Anomaly Score Distributions ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (name, res) in zip(axes, results.items()):
    if res['anomaly_scores'] is not None:
        benign_scores = res['anomaly_scores'][y == 0]
        xss_scores    = res['anomaly_scores'][y == 1]
        ax.hist(benign_scores, bins=50, alpha=0.6, color='#4C72B0',
                label='Benign', density=True)
        ax.hist(xss_scores,    bins=50, alpha=0.6, color='#DD8452',
                label='XSS', density=True)
        ax.set_title(f'{name}', fontweight='bold')
        ax.set_xlabel('Anomaly Score')
        ax.set_ylabel('Density')
        ax.legend()
        ax.grid(alpha=0.3)

plt.suptitle('Anomaly Score Distributions (Benign vs XSS)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("outputs/fig10_score_distributions.png", bbox_inches='tight')
plt.close()
print("[INFO] Saved → outputs/fig10_score_distributions.png")

# ── 7. Summary Table ──────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  FINAL RESULTS SUMMARY")
print("=" * 60)
print(f"\n{'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'ROC-AUC':>10}")
print("-" * 75)
for name, res in results.items():
    auc_str = f"{res['roc_auc']:.4f}" if res['roc_auc'] else "  N/A  "
    print(f"{name:<25} {res['accuracy']:>10.4f} {res['precision']:>10.4f} "
          f"{res['recall']:>10.4f} {res['f1']:>10.4f} {auc_str:>10}")
print("-" * 75)

best = max(results, key=lambda k: results[k]['f1'])
print(f"\n[BEST MODEL by F1]: {best} (F1={results[best]['f1']:.4f})")

# Save summary CSV
summary_rows = []
for name, res in results.items():
    summary_rows.append({
        'Model': name,
        'Accuracy':  round(res['accuracy'],  4),
        'Precision': round(res['precision'], 4),
        'Recall':    round(res['recall'],    4),
        'F1':        round(res['f1'],        4),
        'ROC_AUC':   round(res['roc_auc'],   4) if res['roc_auc'] else None,
        'Avg_Precision': round(res['avg_precision'], 4) if res['avg_precision'] else None,
    })
pd.DataFrame(summary_rows).to_csv("outputs/model_results_summary.csv", index=False)
print("[INFO] Results saved → outputs/model_results_summary.csv")
print("\n[DONE] Anomaly detection complete.")
print("       Run 03_feature_importance.py next.")