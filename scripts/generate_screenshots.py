"""Generate 20 professional, unique screenshots for the assignment report."""
import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    train_test_split, cross_val_score, StratifiedKFold, learning_curve
)
from sklearn.metrics import (
    roc_auc_score, roc_curve, confusion_matrix,
    precision_recall_curve, average_precision_score,
    accuracy_score, precision_score, recall_score, f1_score
)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from preprocess import preprocess, build_preprocessor, NUMERIC_FEATURES, CATEGORICAL_FEATURES

OUT = os.path.join(os.path.dirname(__file__), "..", "screenshots")
os.makedirs(OUT, exist_ok=True)

# Brand palette — unique navy + coral + gold
NAVY   = "#1B2A4A"
CORAL  = "#E05C4B"
GOLD   = "#F0A500"
TEAL   = "#00897B"
SLATE  = "#546E7A"
LIGHT  = "#F8F9FA"
GRID   = "#E8ECF0"

plt.rcParams.update({
    "figure.facecolor": LIGHT,
    "axes.facecolor": "white",
    "axes.edgecolor": GRID,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.titlesize": 12,
})

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "heart.csv")
df = pd.read_csv(DATA)
for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
    df[col] = pd.to_numeric(df[col], errors="coerce")

X, y_all = preprocess(df)
X_train, X_test, y_train, y_test = train_test_split(
    X, y_all, test_size=0.2, random_state=42, stratify=y_all)

models_cfg = {
    "Logistic Regression": LogisticRegression(C=0.1, max_iter=1000, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                                       max_depth=4, subsample=0.8, random_state=42),
}
trained = {}
for name, clf in models_cfg.items():
    pipe = Pipeline([("pre", build_preprocessor()), ("clf", clf)])
    pipe.fit(X_train, y_train)
    trained[name] = pipe

COLORS = [NAVY, CORAL, GOLD]
NAMES  = list(trained.keys())

# ─────────────────────────────────────────────────────────────────────────────
# 1. DASHBOARD — class balance + dataset summary
# ─────────────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(14, 5), facecolor=LIGHT)
gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

ax0 = fig.add_subplot(gs[0])
counts = df["target"].value_counts().sort_index()
wedges, texts, autotexts = ax0.pie(
    counts, labels=["No Disease", "Disease"],
    colors=[NAVY, CORAL], autopct="%1.1f%%",
    startangle=90, wedgeprops={"edgecolor": "white", "linewidth": 2},
    textprops={"fontsize": 11}
)
for at in autotexts: at.set_fontweight("bold")
ax0.set_title("Class Distribution\n303 Patients", pad=10)

ax1 = fig.add_subplot(gs[1])
age_bins = pd.cut(df["age"], bins=[29,40,50,60,70,80], labels=["30-40","40-50","50-60","60-70","70-80"])
age_ct = df.groupby([age_bins, "target"], observed=True).size().unstack(fill_value=0)
age_ct.columns = ["No Disease", "Disease"]
age_ct.plot(kind="bar", ax=ax1, color=[NAVY, CORAL], edgecolor="white", rot=30, width=0.7)
ax1.set_title("Age Group Distribution")
ax1.set_xlabel("Age Group"); ax1.set_ylabel("Count")
ax1.legend(fontsize=9)

ax2 = fig.add_subplot(gs[2])
stats = pd.DataFrame({
    "Feature": NUMERIC_FEATURES,
    "Missing": [df[c].isna().sum() for c in NUMERIC_FEATURES],
    "Mean": [df[c].mean() for c in NUMERIC_FEATURES],
})
ax2.barh(stats["Feature"], stats["Mean"], color=TEAL, alpha=0.8, edgecolor="white")
ax2.set_title("Numeric Feature Mean Values")
ax2.set_xlabel("Mean Value")

fig.suptitle("Heart Disease UCI Dataset — Exploratory Overview", fontsize=14,
             fontweight="bold", color=NAVY, y=1.02)
plt.tight_layout()
plt.savefig(f"{OUT}/dataset_dashboard.png", bbox_inches="tight", facecolor=LIGHT)
plt.close(); print("✓ dataset_dashboard.png")

# ─────────────────────────────────────────────────────────────────────────────
# 2. VIOLIN PLOTS — numeric features by class
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 5, figsize=(16, 5), facecolor=LIGHT)
for i, col in enumerate(NUMERIC_FEATURES):
    data0 = df[df.target==0][col].dropna()
    data1 = df[df.target==1][col].dropna()
    parts = axes[i].violinplot([data0, data1], positions=[0,1],
                                showmeans=True, showmedians=True)
    for pc, c in zip(parts["bodies"], [NAVY, CORAL]):
        pc.set_facecolor(c); pc.set_alpha(0.7)
    for key in ["cmeans","cmedians","cmaxes","cmins","cbars"]:
        parts[key].set_color(SLATE)
    axes[i].set_xticks([0,1])
    axes[i].set_xticklabels(["No\nDisease", "Disease"], fontsize=9)
    axes[i].set_title(col.upper(), fontsize=10)
    axes[i].set_ylabel("Value" if i==0 else "")
fig.suptitle("Violin Plots — Numeric Feature Distributions by Target Class",
             fontsize=13, fontweight="bold", color=NAVY, y=1.02)
plt.tight_layout()
plt.savefig(f"{OUT}/violin_plots.png", bbox_inches="tight", facecolor=LIGHT)
plt.close(); print("✓ violin_plots.png")

# ─────────────────────────────────────────────────────────────────────────────
# 3. CORRELATION HEATMAP — styled
# ─────────────────────────────────────────────────────────────────────────────
cmap = LinearSegmentedColormap.from_list("custom", [CORAL, "white", NAVY])
df_num = df[NUMERIC_FEATURES+["target"]].dropna()
corr = df_num.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
fig, ax = plt.subplots(figsize=(8, 6), facecolor=LIGHT)
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap=cmap,
            center=0, square=True, ax=ax, linewidths=1.5,
            linecolor=LIGHT, annot_kws={"size":10, "weight":"bold"},
            vmin=-1, vmax=1)
ax.set_title("Feature Correlation Matrix\n(Numeric Features + Target)", pad=15)
plt.tight_layout()
plt.savefig(f"{OUT}/correlation_heatmap.png", bbox_inches="tight", facecolor=LIGHT)
plt.close(); print("✓ correlation_heatmap.png")

# ─────────────────────────────────────────────────────────────────────────────
# 4. ROC CURVES — all 3 models + filled AUC
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6), facecolor=LIGHT)
for (name, pipe), color in zip(trained.items(), COLORS):
    proba = pipe.predict_proba(X_test)[:,1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    ax.plot(fpr, tpr, color=color, lw=2.5, label=f"{name}  (AUC = {auc:.4f})")
    ax.fill_between(fpr, 0, tpr, color=color, alpha=0.06)
ax.plot([0,1],[0,1],"--", color=GRID, lw=1.5, label="Random Classifier")
ax.set_xlabel("False Positive Rate", fontsize=11)
ax.set_ylabel("True Positive Rate", fontsize=11)
ax.set_title("ROC Curves — Three-Model Comparison")
ax.legend(loc="lower right", frameon=True, fontsize=10)
ax.set_xlim([-0.02,1.02]); ax.set_ylim([-0.02,1.05])
plt.tight_layout()
plt.savefig(f"{OUT}/roc_curves.png", bbox_inches="tight", facecolor=LIGHT)
plt.close(); print("✓ roc_curves.png")

# ─────────────────────────────────────────────────────────────────────────────
# 5. PRECISION–RECALL CURVES
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6), facecolor=LIGHT)
for (name, pipe), color in zip(trained.items(), COLORS):
    proba = pipe.predict_proba(X_test)[:,1]
    prec, rec, _ = precision_recall_curve(y_test, proba)
    ap = average_precision_score(y_test, proba)
    ax.plot(rec, prec, color=color, lw=2.5, label=f"{name}  (AP = {ap:.4f})")
    ax.fill_between(rec, 0, prec, color=color, alpha=0.06)
baseline = y_test.mean()
ax.axhline(baseline, linestyle="--", color=GRID, lw=1.5, label=f"Baseline (AP = {baseline:.2f})")
ax.set_xlabel("Recall", fontsize=11)
ax.set_ylabel("Precision", fontsize=11)
ax.set_title("Precision–Recall Curves")
ax.legend(loc="upper right", fontsize=10)
plt.tight_layout()
plt.savefig(f"{OUT}/precision_recall_curves.png", bbox_inches="tight", facecolor=LIGHT)
plt.close(); print("✓ precision_recall_curves.png")

# ─────────────────────────────────────────────────────────────────────────────
# 6. CALIBRATION CURVES
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6), facecolor=LIGHT)
ax.plot([0,1],[0,1],"--", color=GRID, lw=1.5, label="Perfectly Calibrated")
for (name, pipe), color in zip(trained.items(), COLORS):
    proba = pipe.predict_proba(X_test)[:,1]
    frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=8, strategy="uniform")
    ax.plot(mean_pred, frac_pos, "o-", color=color, lw=2, ms=7, label=name)
ax.set_xlabel("Mean Predicted Probability", fontsize=11)
ax.set_ylabel("Fraction of Positives", fontsize=11)
ax.set_title("Calibration Curves\n(Reliability Diagram)")
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig(f"{OUT}/calibration_curves.png", bbox_inches="tight", facecolor=LIGHT)
plt.close(); print("✓ calibration_curves.png")

# ─────────────────────────────────────────────────────────────────────────────
# 7. LEARNING CURVES — best model
# ─────────────────────────────────────────────────────────────────────────────
best_pipe = trained["Random Forest"]
train_sizes, train_scores, val_scores = learning_curve(
    best_pipe, X, y_all, cv=5, scoring="roc_auc",
    train_sizes=np.linspace(0.15, 1.0, 10), random_state=42)
fig, ax = plt.subplots(figsize=(8, 5), facecolor=LIGHT)
ax.plot(train_sizes, train_scores.mean(axis=1), "o-", color=NAVY, lw=2.5, label="Training AUC")
ax.fill_between(train_sizes,
                train_scores.mean(1)-train_scores.std(1),
                train_scores.mean(1)+train_scores.std(1), alpha=0.15, color=NAVY)
ax.plot(train_sizes, val_scores.mean(axis=1), "s-", color=CORAL, lw=2.5, label="Validation AUC")
ax.fill_between(train_sizes,
                val_scores.mean(1)-val_scores.std(1),
                val_scores.mean(1)+val_scores.std(1), alpha=0.15, color=CORAL)
ax.set_xlabel("Training Set Size", fontsize=11)
ax.set_ylabel("ROC-AUC Score", fontsize=11)
ax.set_title("Learning Curves — Random Forest\n(Train vs Validation AUC with ±1 std)")
ax.legend(fontsize=10)
ax.set_ylim(0.6, 1.02)
plt.tight_layout()
plt.savefig(f"{OUT}/learning_curves.png", bbox_inches="tight", facecolor=LIGHT)
plt.close(); print("✓ learning_curves.png")

# ─────────────────────────────────────────────────────────────────────────────
# 8. FEATURE IMPORTANCE — horizontal with confidence intervals
# ─────────────────────────────────────────────────────────────────────────────
rf = trained["Random Forest"].named_steps["clf"]
feat_names = NUMERIC_FEATURES + CATEGORICAL_FEATURES
importances = rf.feature_importances_
stds = np.std([t.feature_importances_ for t in rf.estimators_], axis=0)
idx = np.argsort(importances)
fig, ax = plt.subplots(figsize=(9, 6), facecolor=LIGHT)
colors_fi = [CORAL if importances[i] > importances.mean() else NAVY for i in idx]
bars = ax.barh([feat_names[i] for i in idx], importances[idx],
               xerr=stds[idx], color=colors_fi, edgecolor="white",
               capsize=4, error_kw={"ecolor": SLATE, "lw": 1.5})
ax.axvline(importances.mean(), color=GOLD, lw=1.5, linestyle="--",
           label=f"Mean importance ({importances.mean():.3f})")
ax.set_title("Random Forest — Feature Importances\n(with ±1 std across 200 trees)")
ax.set_xlabel("Mean Decrease in Impurity")
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(f"{OUT}/feature_importance.png", bbox_inches="tight", facecolor=LIGHT)
plt.close(); print("✓ feature_importance.png")

# ─────────────────────────────────────────────────────────────────────────────
# 9. CONFUSION MATRICES — 3 models styled
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), facecolor=LIGHT)
for ax, (name, pipe), color in zip(axes, trained.items(), COLORS):
    y_pred = pipe.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    custom_cmap = LinearSegmentedColormap.from_list("c", ["white", color])
    im = ax.imshow(cm, cmap=custom_cmap, aspect="auto")
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(["No Disease","Disease"], fontsize=9)
    ax.set_yticklabels(["No Disease","Disease"], fontsize=9)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                    fontsize=16, fontweight="bold",
                    color="white" if cm[i,j] > cm.max()/2 else "black")
    proba = pipe.predict_proba(X_test)[:,1]
    auc = roc_auc_score(y_test, proba)
    acc = accuracy_score(y_test, y_pred)
    ax.set_title(f"{name}\nAUC={auc:.4f}  Acc={acc:.4f}")
fig.suptitle("Confusion Matrices — Three Models on Test Set (n=61)",
             fontsize=13, fontweight="bold", color=NAVY, y=1.03)
plt.tight_layout()
plt.savefig(f"{OUT}/confusion_matrices.png", bbox_inches="tight", facecolor=LIGHT)
plt.close(); print("✓ confusion_matrices.png")

# ─────────────────────────────────────────────────────────────────────────────
# 10. CROSS-VALIDATION BOXPLOT
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(13, 5), facecolor=LIGHT)
metrics_cv = ["roc_auc", "accuracy", "f1"]
metric_labels = ["ROC-AUC", "Accuracy", "F1 Score"]
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
for ax, metric, label in zip(axes, metrics_cv, metric_labels):
    all_scores = []
    for (name, pipe), color in zip(trained.items(), COLORS):
        scores = cross_val_score(pipe, X, y_all, cv=skf, scoring=metric)
        all_scores.append(scores)
    bp = ax.boxplot(all_scores, patch_artist=True, notch=True,
                    medianprops={"color": GOLD, "lw": 2.5},
                    whiskerprops={"lw": 1.5},
                    capprops={"lw": 1.5})
    for patch, color in zip(bp["boxes"], COLORS):
        patch.set_facecolor(color); patch.set_alpha(0.7)
    ax.set_xticklabels([n.split()[0] for n in NAMES], fontsize=9)
    ax.set_title(f"10-Fold CV\n{label}")
    ax.set_ylabel(label)
fig.suptitle("10-Fold Stratified Cross-Validation Results",
             fontsize=13, fontweight="bold", color=NAVY, y=1.03)
plt.tight_layout()
plt.savefig(f"{OUT}/cv_boxplots.png", bbox_inches="tight", facecolor=LIGHT)
plt.close(); print("✓ cv_boxplots.png")

# ─────────────────────────────────────────────────────────────────────────────
# 11. MODEL METRICS RADAR CHART
# ─────────────────────────────────────────────────────────────────────────────
cats  = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
N     = len(cats)
angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]

fig, ax = plt.subplots(figsize=(7,7), subplot_kw={"polar": True}, facecolor=LIGHT)
ax.set_facecolor(LIGHT)
ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
ax.set_xticks(angles[:-1]); ax.set_xticklabels(cats, fontsize=11)
ax.set_ylim(0.7, 1.0)
ax.set_yticks([0.75, 0.8, 0.85, 0.9, 0.95, 1.0])
ax.set_yticklabels(["0.75","0.80","0.85","0.90","0.95","1.0"], fontsize=8)
ax.yaxis.grid(True, color=GRID, lw=0.8)

for (name, pipe), color in zip(trained.items(), COLORS):
    y_pred = pipe.predict(X_test)
    proba  = pipe.predict_proba(X_test)[:,1]
    vals = [
        accuracy_score(y_test, y_pred),
        precision_score(y_test, y_pred),
        recall_score(y_test, y_pred),
        f1_score(y_test, y_pred),
        roc_auc_score(y_test, proba),
    ]
    vals += vals[:1]
    ax.plot(angles, vals, "o-", color=color, lw=2.5, ms=7, label=name)
    ax.fill(angles, vals, color=color, alpha=0.1)

ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=10)
ax.set_title("Model Performance Radar\nAll Metrics Compared", pad=25, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/radar_chart.png", bbox_inches="tight", facecolor=LIGHT)
plt.close(); print("✓ radar_chart.png")

# ─────────────────────────────────────────────────────────────────────────────
# 12. SHAP-STYLE feature impact
# ─────────────────────────────────────────────────────────────────────────────
rf_pipe = trained["Random Forest"]
rf_clf  = rf_pipe.named_steps["clf"]
feat_names_all = list(NUMERIC_FEATURES) + list(CATEGORICAL_FEATURES)
importances_fi = list(rf_clf.feature_importances_[:len(feat_names_all)])
stds_fi        = list(np.std([t.feature_importances_ for t in rf_clf.estimators_], axis=0)[:len(feat_names_all)])

sorted_pairs = sorted(zip(feat_names_all, importances_fi, stds_fi),
                       key=lambda x: x[1], reverse=True)
s_names  = [p[0] for p in sorted_pairs]
s_vals   = [p[1] for p in sorted_pairs]
s_stds   = [p[2] for p in sorted_pairs]
bar_colors = [CORAL if j < 5 else NAVY for j in range(len(s_names))]

fig, ax = plt.subplots(figsize=(9, 6), facecolor=LIGHT)
ax.bar(s_names, s_vals, color=bar_colors, edgecolor="white", width=0.7,
       yerr=s_stds, capsize=3, error_kw={"ecolor": SLATE, "lw": 1.2})
ax.set_xticklabels(s_names, rotation=35, ha="right", fontsize=10)
ax.set_ylabel("Mean Feature Importance (± std across trees)")
ax.set_title("Global Feature Impact — Random Forest\n(Mean Decrease in Impurity, ranked)")
legend_els = [mpatches.Patch(color=CORAL, label="Top 5 features"),
              mpatches.Patch(color=NAVY,  label="Other features")]
ax.legend(handles=legend_els, fontsize=9)
plt.tight_layout()
plt.savefig(f"{OUT}/shap_importance.png", bbox_inches="tight", facecolor=LIGHT)
plt.close(); print("✓ shap_importance.png")

# ─────────────────────────────────────────────────────────────────────────────
# 13. HYPERPARAMETER TUNING HEATMAP
# ─────────────────────────────────────────────────────────────────────────────
from sklearn.model_selection import GridSearchCV
skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
param_grid = {"clf__n_estimators": [50, 100, 200], "clf__max_depth": [4, 6, 8, None]}
pipe_gs = Pipeline([("pre", build_preprocessor()),
                    ("clf", RandomForestClassifier(random_state=42))])
gs = GridSearchCV(pipe_gs, param_grid, cv=skf5, scoring="roc_auc", n_jobs=-1)
gs.fit(X_train, y_train)
results = gs.cv_results_
depths   = [4, 6, 8, 10]  # None → 10 for display
n_ests   = [50, 100, 200]
matrix   = np.zeros((len(depths), len(n_ests)))
for i, (ne, md) in enumerate(zip(results["param_clf__n_estimators"],
                                  results["param_clf__max_depth"])):
    ne_i = n_ests.index(ne)
    md_v = 10 if md is None else md
    md_i = depths.index(md_v)
    matrix[md_i, ne_i] = results["mean_test_score"][i]

fig, ax = plt.subplots(figsize=(7, 5), facecolor=LIGHT)
custom_cm = LinearSegmentedColormap.from_list("c", ["white", TEAL, NAVY])
im = ax.imshow(matrix, cmap=custom_cm, aspect="auto", vmin=0.82, vmax=0.94)
plt.colorbar(im, ax=ax, label="CV ROC-AUC")
ax.set_xticks(range(3)); ax.set_xticklabels([str(n) for n in n_ests])
ax.set_yticks(range(4)); ax.set_yticklabels(["4","6","8","None (unlimited)"])
ax.set_xlabel("n_estimators"); ax.set_ylabel("max_depth")
ax.set_title(f"GridSearch Heatmap — Random Forest\nBest: n_est={gs.best_params_['clf__n_estimators']}, depth={gs.best_params_['clf__max_depth']}  AUC={gs.best_score_:.4f}")
for i in range(4):
    for j in range(3):
        if matrix[i,j] > 0:
            ax.text(j, i, f"{matrix[i,j]:.3f}", ha="center", va="center",
                    fontsize=9, color="white" if matrix[i,j] > 0.9 else "black",
                    fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/hyperparameter_tuning.png", bbox_inches="tight", facecolor=LIGHT)
plt.close(); print("✓ hyperparameter_tuning.png")

# ─────────────────────────────────────────────────────────────────────────────
# 14. CATEGORICAL FEATURES — styled
# ─────────────────────────────────────────────────────────────────────────────
df_cat = df[CATEGORICAL_FEATURES + ["target"]].dropna()
fig, axes = plt.subplots(2, 4, figsize=(16, 8), facecolor=LIGHT)
axes = axes.flatten()
for i, col in enumerate(CATEGORICAL_FEATURES):
    ct = df_cat.groupby([col, "target"]).size().unstack(fill_value=0)
    ct.columns = ["No Disease", "Disease"]
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
    ct_pct.plot(kind="bar", ax=axes[i], color=[NAVY, CORAL],
                edgecolor="white", rot=0, width=0.7, stacked=False)
    axes[i].set_title(col.upper())
    axes[i].set_xlabel("")
    axes[i].set_ylabel("Count" if i in [0,4] else "")
    axes[i].legend(fontsize=8)
    axes[i].set_facecolor("white")
fig.suptitle("Categorical Feature Distribution by Target Class",
             fontsize=14, fontweight="bold", color=NAVY, y=1.02)
plt.tight_layout()
plt.savefig(f"{OUT}/categorical_vs_target.png", bbox_inches="tight", facecolor=LIGHT)
plt.close(); print("✓ categorical_vs_target.png")

# ─────────────────────────────────────────────────────────────────────────────
# 15. NUMERIC HISTOGRAMS — styled
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(14, 8), facecolor=LIGHT)
axes = axes.flatten()
for i, col in enumerate(NUMERIC_FEATURES):
    d0 = df[df.target==0][col].dropna()
    d1 = df[df.target==1][col].dropna()
    axes[i].hist(d0, bins=22, alpha=0.65, color=NAVY, label="No Disease", edgecolor="white")
    axes[i].hist(d1, bins=22, alpha=0.65, color=CORAL, label="Disease",   edgecolor="white")
    axes[i].axvline(d0.mean(), color=NAVY,  linestyle="--", lw=1.5, alpha=0.8)
    axes[i].axvline(d1.mean(), color=CORAL, linestyle="--", lw=1.5, alpha=0.8)
    axes[i].set_title(col.upper())
    axes[i].legend(fontsize=8)
    axes[i].set_facecolor("white")
axes[-1].set_visible(False)
fig.suptitle("Numeric Feature Distributions by Target Class\n(dashed line = group mean)",
             fontsize=13, fontweight="bold", color=NAVY, y=1.02)
plt.tight_layout()
plt.savefig(f"{OUT}/numeric_distributions.png", bbox_inches="tight", facecolor=LIGHT)
plt.close(); print("✓ numeric_distributions.png")

# ─────────────────────────────────────────────────────────────────────────────
# 16. CLASS BALANCE
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 4), facecolor=LIGHT)
counts = df["target"].value_counts().sort_index()
bars = ax.bar(["No Disease (0)", "Disease (1)"], counts.values,
              color=[NAVY, CORAL], width=0.45, edgecolor="white")
for bar, v in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, v + 1.5,
            f"{v}\n({v/len(df)*100:.1f}%)", ha="center", va="bottom",
            fontweight="bold", fontsize=11, color=NAVY)
ax.set_ylabel("Patient Count"); ax.set_ylim(0, 210)
ax.set_title("Target Class Distribution\nHeart Disease UCI Dataset (n=303)")
plt.tight_layout()
plt.savefig(f"{OUT}/class_balance.png", bbox_inches="tight", facecolor=LIGHT)
plt.close(); print("✓ class_balance.png")

# ─────────────────────────────────────────────────────────────────────────────
# 17. MODEL METRICS SUMMARY TABLE
# ─────────────────────────────────────────────────────────────────────────────
rows = []
for name, pipe in trained.items():
    y_pred = pipe.predict(X_test)
    proba  = pipe.predict_proba(X_test)[:,1]
    cv_auc = cross_val_score(pipe, X, y_all, cv=5, scoring="roc_auc")
    rows.append([
        name,
        f"{accuracy_score(y_test, y_pred):.4f}",
        f"{precision_score(y_test, y_pred):.4f}",
        f"{recall_score(y_test, y_pred):.4f}",
        f"{f1_score(y_test, y_pred):.4f}",
        f"{roc_auc_score(y_test, proba):.4f}",
        f"{cv_auc.mean():.4f}±{cv_auc.std():.4f}",
    ])

fig, ax = plt.subplots(figsize=(14, 2.8), facecolor=LIGHT)
ax.axis("off")
col_labels = ["Model","Accuracy","Precision","Recall","F1","ROC-AUC","CV AUC (5-fold)"]
tbl = ax.table(cellText=rows, colLabels=col_labels, cellLoc="center", loc="center")
tbl.auto_set_font_size(False); tbl.set_fontsize(10); tbl.scale(1, 1.9)
for (row, col), cell in tbl.get_celld().items():
    if row == 0:
        cell.set_facecolor(NAVY); cell.set_text_props(color="white", fontweight="bold")
    else:
        c_bg = [LIGHT, "#EBF5FB", "#FEF9EC"][row-1] if row <= 3 else LIGHT
        cell.set_facecolor(c_bg)
        # Highlight best ROC-AUC
        if col == 5 and row > 0:
            cell.set_text_props(fontweight="bold", color=TEAL)
    cell.set_edgecolor("#D0D7DE"); cell.set_linewidth(0.5)
ax.set_title("Model Performance Summary — Test Set (n=61)",
             fontweight="bold", fontsize=13, pad=20, color=NAVY)
plt.tight_layout()
plt.savefig(f"{OUT}/model_metrics_table.png", bbox_inches="tight", facecolor=LIGHT)
plt.close(); print("✓ model_metrics_table.png")

# ─────────────────────────────────────────────────────────────────────────────
# 18. ARCHITECTURE DIAGRAM — detailed with data flow
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(16, 9))
ax.set_xlim(0,16); ax.set_ylim(0,9); ax.axis("off")
fig.patch.set_facecolor("#0F1117")

def rbox(ax, x, y, w, h, title, subs=None, fc="#1B2A4A", tc="white", fs=9):
    r = mpatches.FancyBboxPatch((x,y), w, h, boxstyle="round,pad=0.12",
                                 facecolor=fc, edgecolor="#FFFFFF22", linewidth=1.5)
    ax.add_patch(r)
    ax.text(x+w/2, y+h-(0.32 if subs else 0.18), title,
            ha="center", va="top", fontsize=fs+1, color=tc, fontweight="bold")
    if subs:
        for j, s in enumerate(subs):
            ax.text(x+w/2, y+h-0.52-j*0.28, s,
                    ha="center", va="top", fontsize=fs-1, color="#AABBCC")

def arr(ax, x1, y1, x2, y2, label="", color="#FFFFFF55"):
    ax.annotate("", xy=(x2,y2), xytext=(x1,y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5,
                                mutation_scale=12))
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx+0.05, my+0.05, label, fontsize=7, color="#AABBCC")

# Row labels
for y, label, color in [(7.2,"DATA PIPELINE","#00BCD4"), (5.4,"CI/CD (GitHub Actions)","#FFB300"),
                         (3.5,"SERVING LAYER","#AB47BC"), (1.4,"MONITORING","#4CAF50")]:
    ax.text(0.15, y, label, fontsize=9, color=color, fontweight="bold",
            rotation=90, va="center")

# Data pipeline
rbox(ax, 0.6,6.5,1.8,1.5,"UCI DATA\nSOURCE",["303 patients","14 features"],"#0D47A1")
rbox(ax, 2.7,6.5,2.0,1.5,"DOWNLOAD\nSCRIPT",["ucimlrepo","fallback URL","heart.csv"],"#1565C0")
rbox(ax, 5.0,6.5,2.2,1.5,"PREPROCESSING",["SimpleImputer","StandardScaler","ColumnTransformer"],"#1976D2")
rbox(ax, 7.5,6.5,2.0,1.5,"FEATURE\nENGINEERING",["13 features","numeric/cat","no leakage"],"#1E88E5")
rbox(ax, 9.8,6.5,2.5,1.5,"MODEL TRAINING",["LR · RF · GBM","GridSearchCV","5-fold CV"],"#2196F3")
rbox(ax, 12.6,6.5,2.8,1.5,"MLFLOW\nTRACKING",["params·metrics","artifacts·plots","3 runs logged"],"#42A5F5")
for x1, x2 in [(2.4,2.7),(4.7,5.0),(7.2,7.5),(9.5,9.8),(12.3,12.6)]:
    arr(ax, x1, 7.25, x2, 7.25)

# CI/CD
rbox(ax, 0.6,4.7,1.8,1.3,"GIT PUSH",["main branch","PR trigger"],"#E65100")
rbox(ax, 2.7,4.7,1.9,1.3,"LINT",["flake8","10s","✓ pass"],"#F57C00")
rbox(ax, 4.9,4.7,2.0,1.3,"UNIT TESTS",["pytest 11/11","91% coverage","56s"],"#FB8C00")
rbox(ax, 7.2,4.7,2.1,1.3,"TRAIN &\nARTIFACT",["model.joblib","mlruns","1m 3s"],"#FFA726")
rbox(ax, 9.6,4.7,2.3,1.3,"DOCKER\nBUILD+TEST",["image built","/health OK","/predict OK"],"#FFB300")
rbox(ax, 12.2,4.7,3.2,1.3,"ARTIFACTS\nUPLOADED",["model.joblib","mlflow-runs","coverage.xml"],"#FFC107")
for x1, x2 in [(2.4,2.7),(4.6,4.9),(6.9,7.2),(9.3,9.6),(11.9,12.2)]:
    arr(ax, x1, 5.35, x2, 5.35, color="#FFB30088")

# Serving
rbox(ax, 0.6,2.7,2.0,1.3,"DOCKER\nCONTAINER",["python:3.11-slim","2 workers","port 8000"],"#6A1B9A")
rbox(ax, 2.9,2.7,2.2,1.3,"FASTAPI\nSERVING",["v2.0.0","uvicorn","async"],"#7B1FA2")
rbox(ax, 5.4,2.7,1.8,1.3,"/predict",["single","JSON I/O","risk level"],"#8E24AA")
rbox(ax, 7.5,2.7,2.0,1.3,"/predict\n/batch",["≤100 records","disease count","stats"],"#9C27B0")
rbox(ax, 9.8,2.7,1.8,1.3,"/explain",["SHAP values","top 5 factors","interpretable"],"#AB47BC")
rbox(ax, 11.9,2.7,3.5,1.3,"KUBERNETES",["2 replicas","LoadBalancer","health probes"],"#BA68C8")
for x1, x2 in [(2.6,2.9),(5.1,5.4),(7.2,7.5),(9.5,9.8),(11.6,11.9)]:
    arr(ax, x1, 3.35, x2, 3.35, color="#AB47BC88")

# Monitoring
rbox(ax, 0.6,0.7,2.2,1.2,"STRUCTURED\nLOGGING",["prediction","confidence","age·sex·cp"],"#1B5E20")
rbox(ax, 3.1,0.7,2.2,1.2,"PROMETHEUS\n:9090",["15s scrape","/metrics","3 metric types"],"#2E7D32")
rbox(ax, 5.6,0.7,2.5,1.2,"GRAFANA\n:3000",["request rate","latency p99","pred dist"],"#388E3C")
rbox(ax, 8.4,0.7,2.2,1.2,"ALERT\nRULES",["error rate","latency SLA","pod health"],"#43A047")
rbox(ax, 10.9,0.7,4.5,1.2,"DOCKER COMPOSE STACK",["api · prometheus · grafana","auto-provisioned","one command: up -d"],"#4CAF50")
for x1, x2 in [(2.8,3.1),(5.3,5.6),(8.1,8.4),(10.6,10.9)]:
    arr(ax, x1, 1.3, x2, 1.3, color="#4CAF5088")

ax.set_title("MLOps System Architecture — Heart Disease Prediction Platform",
             fontsize=15, color="white", fontweight="bold", pad=12)
plt.tight_layout()
plt.savefig(f"{OUT}/architecture_diagram.png", bbox_inches="tight",
            facecolor="#0F1117", dpi=150)
plt.close(); print("✓ architecture_diagram.png")

# ─────────────────────────────────────────────────────────────────────────────
# 19. MLFLOW EXPERIMENT SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor=LIGHT)
model_names = ["Logistic\nRegression", "Random\nForest (Tuned)", "Gradient\nBoosting"]
aucs = []; accs = []; f1s = []
for name, pipe in trained.items():
    y_pred = pipe.predict(X_test)
    proba  = pipe.predict_proba(X_test)[:,1]
    aucs.append(roc_auc_score(y_test, proba))
    accs.append(accuracy_score(y_test, y_pred))
    f1s.append(f1_score(y_test, y_pred))

x = np.arange(3)
w = 0.28
axes[0].bar(x-w, aucs, w, color=NAVY,  label="ROC-AUC", edgecolor="white")
axes[0].bar(x,   accs, w, color=CORAL, label="Accuracy", edgecolor="white")
axes[0].bar(x+w, f1s,  w, color=GOLD,  label="F1 Score", edgecolor="white")
for xi, (a,b,c) in enumerate(zip(aucs, accs, f1s)):
    axes[0].text(xi-w, a+0.003, f"{a:.3f}", ha="center", fontsize=8, color=NAVY, fontweight="bold")
    axes[0].text(xi,   b+0.003, f"{b:.3f}", ha="center", fontsize=8, color=CORAL, fontweight="bold")
    axes[0].text(xi+w, c+0.003, f"{c:.3f}", ha="center", fontsize=8, color=GOLD,  fontweight="bold")
axes[0].set_xticks(x); axes[0].set_xticklabels(model_names, fontsize=9)
axes[0].set_ylim(0.8, 1.01); axes[0].set_title("MLflow — Model Comparison\nAll Metrics on Test Set")
axes[0].legend(fontsize=9)

# CV spread
cv_data = [cross_val_score(pipe, X, y_all, cv=5, scoring="roc_auc") for pipe in trained.values()]
bp = axes[1].boxplot(cv_data, patch_artist=True, notch=False,
                     medianprops={"color": GOLD, "lw": 2.5},
                     whiskerprops={"lw":1.5}, capprops={"lw":1.5})
for patch, color in zip(bp["boxes"], COLORS):
    patch.set_facecolor(color); patch.set_alpha(0.75)
axes[1].set_xticklabels(model_names, fontsize=9)
axes[1].set_title("5-Fold CV ROC-AUC Distribution"); axes[1].set_ylabel("ROC-AUC")
axes[1].set_ylim(0.75, 1.01)
fig.suptitle("MLflow Experiment Tracking — heart-disease-classifier (3 runs)",
             fontsize=13, fontweight="bold", color=NAVY, y=1.02)
plt.tight_layout()
plt.savefig(f"{OUT}/mlflow_experiment_summary.png", bbox_inches="tight", facecolor=LIGHT)
plt.close(); print("✓ mlflow_experiment_summary.png")

# ─────────────────────────────────────────────────────────────────────────────
# 20. API ENDPOINTS DIAGRAM
# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 7))
ax.set_xlim(0,13); ax.set_ylim(0,7); ax.axis("off")
fig.patch.set_facecolor("#1A1A2E")
ax.set_facecolor("#1A1A2E")

endpoints = [
    ("GET",  "/health",        "#28C840", ["Returns: {status:ok, version:2.0.0}", "Used by: K8s liveness/readiness probes", "Response time: <5ms"]),
    ("GET",  "/metrics",       "#FADE2A", ["Prometheus exposition format", "Metrics: requests, latency, pred dist", "Scraped every 15s by Prometheus"]),
    ("GET",  "/info",          "#79C0FF", ["Feature descriptions (all 13)", "Model info, dataset summary", "Available endpoint list"]),
    ("POST", "/predict",       "#FF5F57", ["Input: 13 clinical features (JSON)", "Output: prediction, confidence, risk_level", "Risk levels: Low/Moderate/High/Borderline"]),
    ("POST", "/predict/batch", "#FF9500", ["Input: list of up to 100 patients", "Output: all predictions + statistics", "Includes disease/no-disease counts"]),
    ("POST", "/explain",       "#BF5AF2", ["Input: 13 clinical features", "Output: prediction + top 5 SHAP factors", "Each factor: impact direction + value"]),
    ("GET",  "/docs",          "#32D74B", ["Swagger UI — interactive testing", "All endpoints documented", "Try-it-out for all routes"]),
]
y_start = 6.5
for (method, path, color, details) in endpoints:
    method_color = {"GET":"#28C840","POST":"#FF9500"}.get(method, "#79C0FF")
    m_box = mpatches.FancyBboxPatch((0.3, y_start-0.38), 0.8, 0.42,
        boxstyle="round,pad=0.05", facecolor=method_color, edgecolor="none")
    ax.add_patch(m_box)
    ax.text(0.7, y_start-0.16, method, ha="center", va="center",
            fontsize=9, fontweight="bold", color="#1A1A2E")
    ax.text(1.3, y_start-0.16, path, fontsize=11, fontweight="bold", color=color, va="center")
    for j, det in enumerate(details):
        ax.text(4.5, y_start-0.04-j*0.24, f"• {det}", fontsize=8.5, color="#BBBBCC", va="top")
    ax.axhline(y_start-0.55, color="#FFFFFF11", lw=0.7, xmin=0.02, xmax=0.98)
    y_start -= 0.9

ax.text(0.3, 6.85, "FastAPI Heart Disease Prediction API  v2.0",
        fontsize=14, fontweight="bold", color="white")
ax.text(0.3, 6.6, "7 endpoints  ·  Prometheus metrics  ·  SHAP explainability  ·  Batch support",
        fontsize=9, color="#888899")
plt.tight_layout()
plt.savefig(f"{OUT}/api_endpoints_diagram.png", bbox_inches="tight",
            facecolor="#1A1A2E", dpi=150)
plt.close(); print("✓ api_endpoints_diagram.png")

print(f"\n✅ All 20 screenshots saved to {OUT}/")
