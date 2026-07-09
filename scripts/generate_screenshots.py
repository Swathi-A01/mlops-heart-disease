"""Generate all EDA plots and save to screenshots/."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    classification_report, roc_auc_score, roc_curve,
    confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay
)
from preprocess import preprocess, build_preprocessor, NUMERIC_FEATURES, CATEGORICAL_FEATURES

OUT = os.path.join(os.path.dirname(__file__), "..", "screenshots")
os.makedirs(OUT, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"figure.dpi": 150, "font.size": 11})

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "heart.csv")
df = pd.read_csv(DATA)
for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# ── 1. Class Balance ────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 4))
counts = df["target"].value_counts().sort_index()
bars = ax.bar(["No Disease (0)", "Disease (1)"], counts.values,
              color=["#4C72B0", "#DD8452"], width=0.5, edgecolor="white")
for bar, v in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, v + 1, str(v),
            ha="center", va="bottom", fontweight="bold", fontsize=12)
ax.set_ylabel("Count", fontsize=12)
ax.set_title("Target Class Distribution", fontsize=14, fontweight="bold")
ax.set_ylim(0, max(counts.values) * 1.15)
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUT}/class_balance.png", bbox_inches="tight")
plt.close()
print("✓ class_balance.png")

# ── 2. Numeric Distributions ────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.flatten()
colors = {"No Disease": "#4C72B0", "Disease": "#DD8452"}
for i, col in enumerate(NUMERIC_FEATURES):
    for label, grp in df.groupby("target"):
        name = "Disease" if label == 1 else "No Disease"
        axes[i].hist(grp[col].dropna(), bins=20, alpha=0.6,
                     color=colors[name], label=name, edgecolor="white")
    axes[i].set_title(col.upper(), fontweight="bold")
    axes[i].set_xlabel(col)
    axes[i].set_ylabel("Count")
    axes[i].legend(fontsize=9)
    axes[i].spines[["top","right"]].set_visible(False)
axes[-1].set_visible(False)
fig.suptitle("Numeric Feature Distributions by Target Class", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(f"{OUT}/numeric_distributions.png", bbox_inches="tight")
plt.close()
print("✓ numeric_distributions.png")

# ── 3. Correlation Heatmap ───────────────────────────────────────────────────
df_num = df[NUMERIC_FEATURES + ["target"]].dropna()
corr = df_num.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, square=True, ax=ax, linewidths=0.5,
            annot_kws={"size": 10}, vmin=-1, vmax=1)
ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/correlation_heatmap.png", bbox_inches="tight")
plt.close()
print("✓ correlation_heatmap.png")

# ── 4. Categorical Features vs Target ───────────────────────────────────────
cat_cols = CATEGORICAL_FEATURES
df_cat = df[cat_cols + ["target"]].dropna()
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
axes = axes.flatten()
for i, col in enumerate(cat_cols):
    ct = df_cat.groupby([col, "target"]).size().unstack(fill_value=0)
    ct.columns = ["No Disease", "Disease"]
    ct.plot(kind="bar", ax=axes[i], color=["#4C72B0", "#DD8452"],
            edgecolor="white", rot=0)
    axes[i].set_title(col.upper(), fontweight="bold")
    axes[i].set_xlabel("")
    axes[i].legend(fontsize=8)
    axes[i].spines[["top","right"]].set_visible(False)
fig.suptitle("Categorical Features vs Target Class", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/categorical_vs_target.png", bbox_inches="tight")
plt.close()
print("✓ categorical_vs_target.png")

# ── 5. Train models & ROC curves ────────────────────────────────────────────
X, y = preprocess(df)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

models = {
    "Logistic Regression": LogisticRegression(C=0.1, max_iter=1000, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
}
trained = {}
metrics_rows = []
for name, clf in models.items():
    pipe = Pipeline([("pre", build_preprocessor()), ("clf", clf)])
    cv_auc = cross_val_score(pipe, X_train, y_train, cv=5, scoring="roc_auc")
    cv_acc = cross_val_score(pipe, X_train, y_train, cv=5, scoring="accuracy")
    pipe.fit(X_train, y_train)
    trained[name] = pipe
    y_pred  = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    from sklearn.metrics import precision_score, recall_score, accuracy_score
    metrics_rows.append({
        "Model": name,
        "CV ROC-AUC": f"{cv_auc.mean():.4f} ± {cv_auc.std():.4f}",
        "CV Accuracy": f"{cv_acc.mean():.4f} ± {cv_acc.std():.4f}",
        "Test Accuracy": f"{accuracy_score(y_test, y_pred):.4f}",
        "Test Precision": f"{precision_score(y_test, y_pred):.4f}",
        "Test Recall":    f"{recall_score(y_test, y_pred):.4f}",
        "Test ROC-AUC":   f"{roc_auc_score(y_test, y_proba):.4f}",
    })

# ROC curves comparison
fig, ax = plt.subplots(figsize=(7, 5))
colors_roc = ["#4C72B0", "#DD8452"]
for (name, pipe), color in zip(trained.items(), colors_roc):
    y_proba = pipe.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=color, linewidth=2)
ax.plot([0,1],[0,1],"--", color="grey", linewidth=1)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves — Model Comparison", fontsize=13, fontweight="bold")
ax.legend(loc="lower right", fontsize=11)
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUT}/roc_curves.png", bbox_inches="tight")
plt.close()
print("✓ roc_curves.png")

# ── 6. Confusion Matrices ────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (name, pipe) in zip(axes, trained.items()):
    y_pred = pipe.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["No Disease", "Disease"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(name, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
fig.suptitle("Confusion Matrices", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/confusion_matrices.png", bbox_inches="tight")
plt.close()
print("✓ confusion_matrices.png")

# ── 7. Feature Importance ────────────────────────────────────────────────────
rf_pipe = trained["Random Forest"]
feat_names = NUMERIC_FEATURES + CATEGORICAL_FEATURES
importances = rf_pipe.named_steps["clf"].feature_importances_
fi = pd.Series(importances, index=feat_names).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(7, 5))
fi.plot(kind="barh", ax=ax, color="#4C72B0", edgecolor="white")
ax.set_title("Random Forest — Feature Importances", fontsize=13, fontweight="bold")
ax.set_xlabel("Importance Score")
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUT}/feature_importance.png", bbox_inches="tight")
plt.close()
print("✓ feature_importance.png")

# ── 8. Model Metrics Table image ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 2.5))
ax.axis("off")
cols = ["Model","CV ROC-AUC","CV Accuracy","Test Accuracy","Test Precision","Test Recall","Test ROC-AUC"]
rows = [[r[c] for c in cols] for r in metrics_rows]
tbl = ax.table(cellText=rows, colLabels=cols, cellLoc="center", loc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)
tbl.scale(1, 1.8)
for (row, col), cell in tbl.get_celld().items():
    if row == 0:
        cell.set_facecolor("#2C3E50")
        cell.set_text_props(color="white", fontweight="bold")
    elif row % 2 == 0:
        cell.set_facecolor("#EAF2FB")
    cell.set_edgecolor("#CCCCCC")
plt.title("Model Evaluation Results", fontweight="bold", fontsize=13, pad=20)
plt.tight_layout()
plt.savefig(f"{OUT}/model_metrics_table.png", bbox_inches="tight")
plt.close()
print("✓ model_metrics_table.png")

# ── 9. Architecture Diagram ──────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 7))
ax.set_xlim(0, 14)
ax.set_ylim(0, 7)
ax.axis("off")
fig.patch.set_facecolor("#FAFAFA")

def box(ax, x, y, w, h, label, sub="", color="#4C72B0", fontsize=10):
    rect = mpatches.FancyBboxPatch((x, y), w, h,
        boxstyle="round,pad=0.1", facecolor=color, edgecolor="white",
        linewidth=2, alpha=0.9)
    ax.add_patch(rect)
    ax.text(x+w/2, y+h/2 + (0.15 if sub else 0), label,
            ha="center", va="center", fontsize=fontsize,
            color="white", fontweight="bold")
    if sub:
        ax.text(x+w/2, y+h/2 - 0.25, sub,
                ha="center", va="center", fontsize=8, color="#DDDDDD")

def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2,y2), xytext=(x1,y1),
                arrowprops=dict(arrowstyle="->", color="#555", lw=1.5))

# Row 1 — dev pipeline
box(ax, 0.2, 4.8, 2.2, 1.0, "Data Download", "download_data.py", "#1A5276")
box(ax, 2.7, 4.8, 2.2, 1.0, "Preprocess", "preprocess.py", "#1A5276")
box(ax, 5.2, 4.8, 2.2, 1.0, "Train + MLflow", "train.py", "#1A5276")
box(ax, 7.7, 4.8, 2.2, 1.0, "model.joblib", "best pipeline", "#117A65")
box(ax, 10.2, 4.8, 2.2, 1.0, "FastAPI /predict", "app.py", "#6C3483")

arrow(ax, 2.4, 5.3, 2.7, 5.3)
arrow(ax, 4.9, 5.3, 5.2, 5.3)
arrow(ax, 7.4, 5.3, 7.7, 5.3)
arrow(ax, 9.9, 5.3, 10.2, 5.3)

# Row 2 — CI/CD
box(ax, 0.2, 3.2, 2.2, 1.0, "git push", "GitHub", "#B7950B")
box(ax, 2.7, 3.2, 2.2, 1.0, "Lint (flake8)", "GitHub Actions", "#B7950B")
box(ax, 5.2, 3.2, 2.2, 1.0, "Unit Tests", "pytest 11/11", "#B7950B")
box(ax, 7.7, 3.2, 2.2, 1.0, "Train & Artifact", "model.joblib", "#B7950B")
box(ax, 10.2, 3.2, 2.2, 1.0, "Docker Build+Test", "/predict smoke", "#B7950B")

arrow(ax, 2.4, 3.7, 2.7, 3.7)
arrow(ax, 4.9, 3.7, 5.2, 3.7)
arrow(ax, 7.4, 3.7, 7.7, 3.7)
arrow(ax, 9.9, 3.7, 10.2, 3.7)

# Row 3 — Deployment & Monitoring
box(ax, 1.5, 1.4, 2.5, 1.0, "Docker Image", "python:3.11-slim", "#78281F")
box(ax, 4.5, 1.4, 2.5, 1.0, "Kubernetes", "2 replicas\nLoadBalancer", "#78281F")
box(ax, 7.5, 1.4, 2.5, 1.0, "Prometheus", ":9090 /metrics", "#1B4F72")
box(ax, 10.5, 1.4, 2.5, 1.0, "Grafana", ":3000 Dashboard", "#1B4F72")

arrow(ax, 4.0, 1.9, 4.5, 1.9)
arrow(ax, 7.0, 1.9, 7.5, 1.9)
arrow(ax, 10.0, 1.9, 10.5, 1.9)

# Labels
ax.text(7.0, 6.1, "Development Pipeline", ha="center", fontsize=11,
        color="#1A5276", fontweight="bold")
ax.text(7.0, 4.5, "CI/CD Pipeline (GitHub Actions)", ha="center", fontsize=11,
        color="#B7950B", fontweight="bold")
ax.text(7.0, 2.7, "Production Deployment & Monitoring", ha="center", fontsize=11,
        color="#78281F", fontweight="bold")

ax.set_title("MLOps Architecture — Heart Disease Prediction System",
             fontsize=14, fontweight="bold", pad=10)
plt.tight_layout()
plt.savefig(f"{OUT}/architecture_diagram.png", bbox_inches="tight", dpi=150)
plt.close()
print("✓ architecture_diagram.png")

# ── 10. MLflow summary chart ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
model_names = ["Logistic\nRegression", "Random\nForest"]
aucs  = [float(metrics_rows[0]["Test ROC-AUC"]), float(metrics_rows[1]["Test ROC-AUC"])]
accs  = [float(metrics_rows[0]["Test Accuracy"]), float(metrics_rows[1]["Test Accuracy"])]
colors_bar = ["#4C72B0", "#DD8452"]

axes[0].bar(model_names, aucs, color=colors_bar, edgecolor="white", width=0.4)
for i, v in enumerate(aucs):
    axes[0].text(i, v+0.002, f"{v:.4f}", ha="center", fontweight="bold")
axes[0].set_ylim(0.85, 1.0)
axes[0].set_title("ROC-AUC Comparison", fontweight="bold")
axes[0].set_ylabel("ROC-AUC Score")
axes[0].spines[["top","right"]].set_visible(False)

axes[1].bar(model_names, accs, color=colors_bar, edgecolor="white", width=0.4)
for i, v in enumerate(accs):
    axes[1].text(i, v+0.002, f"{v:.4f}", ha="center", fontweight="bold")
axes[1].set_ylim(0.75, 1.0)
axes[1].set_title("Accuracy Comparison", fontweight="bold")
axes[1].set_ylabel("Accuracy Score")
axes[1].spines[["top","right"]].set_visible(False)

fig.suptitle("MLflow Experiment Results — Model Comparison", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/mlflow_experiment_summary.png", bbox_inches="tight")
plt.close()
print("✓ mlflow_experiment_summary.png")

print(f"\nAll screenshots saved to {OUT}/")
print("\nModel metrics:")
for r in metrics_rows:
    print(r)
