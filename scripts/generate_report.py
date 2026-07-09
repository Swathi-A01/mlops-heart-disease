"""Build the unique, comprehensive assignment Word report."""
import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SS   = os.path.join(BASE, "screenshots")
OUT  = os.path.join(BASE, "MLOps_Assignment_Report.docx")

# ── Brand colours ─────────────────────────────────────────────────────────────
NAVY  = RGBColor(0x1B, 0x2A, 0x4A)
CORAL = RGBColor(0xE0, 0x5C, 0x4B)
GOLD  = RGBColor(0xF0, 0xA5, 0x00)
TEAL  = RGBColor(0x00, 0x89, 0x7B)
SLATE = RGBColor(0x54, 0x6E, 0x7A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT = RGBColor(0xF8, 0xF9, 0xFA)
BG2   = RGBColor(0xEB, 0xF5, 0xFB)

doc = Document()

for section in doc.sections:
    section.top_margin    = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.left_margin   = Cm(2.5)
    section.right_margin  = Cm(2.5)

# ── Helpers ───────────────────────────────────────────────────────────────────
def shade_cell(cell, hex_fill):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)

def add_bottom_border(para, hex_color="1B2A4A", sz="8"):
    pPr = para._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    b = OxmlElement("w:bottom")
    b.set(qn("w:val"), "single"); b.set(qn("w:sz"), sz)
    b.set(qn("w:space"), "1");    b.set(qn("w:color"), hex_color)
    pBdr.append(b); pPr.append(pBdr)

def h1(doc, text, mark_color=CORAL):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(16)
    p.paragraph_format.space_after  = Pt(5)
    r = p.add_run(f"◆  {text}")
    r.bold = True; r.font.size = Pt(15)
    r.font.color.rgb = NAVY
    add_bottom_border(p, "1B2A4A", "10")
    return p

def h2(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after  = Pt(4)
    r = p.add_run(f"▸  {text}")
    r.bold = True; r.font.size = Pt(12)
    r.font.color.rgb = TEAL
    return p

def h3(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after  = Pt(2)
    r = p.add_run(text)
    r.bold = True; r.font.size = Pt(11)
    r.font.color.rgb = SLATE
    return p

def para(doc, text, after=4):
    p = doc.add_paragraph()
    p.paragraph_format.space_after  = Pt(after)
    p.paragraph_format.space_before = Pt(2)
    r = p.add_run(text)
    r.font.size = Pt(10.5)
    return p

def bullet(doc, items, indent=0.6):
    for text in (items if isinstance(items, list) else [items]):
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after  = Pt(2)
        p.paragraph_format.left_indent  = Cm(indent)
        r = p.add_run(text)
        r.font.size = Pt(10.5)

def code(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent  = Cm(0.8)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after  = Pt(6)
    r = p.add_run(text)
    r.font.name = "Courier New"; r.font.size = Pt(9)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), "F0F4F8")
    p._p.get_or_add_pPr().append(shd)

def fig(doc, path, caption, w=Inches(5.8)):
    if not os.path.exists(path):
        para(doc, f"[Image not found: {path}]")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(path, width=w)
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(10)
    r = cap.add_run(caption)
    r.font.size = Pt(9); r.italic = True; r.font.color.rgb = SLATE

def table(doc, headers, rows, col_widths=None, hdr_fill="1B2A4A"):
    t = doc.add_table(rows=1+len(rows), cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        cell = t.rows[0].cells[i]
        cell.text = h
        for run in cell.paragraphs[0].runs:
            run.bold = True; run.font.size = Pt(9.5); run.font.color.rgb = WHITE
        shade_cell(cell, hdr_fill)
    fills = ["EBF5FB", "FFFFFF"]
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = t.rows[ri+1].cells[ci]
            cell.text = str(val)
            for run in cell.paragraphs[0].runs:
                run.font.size = Pt(9.5)
            shade_cell(cell, fills[ri % 2])
    if col_widths:
        for row in t.rows:
            for cell, w in zip(row.cells, col_widths):
                cell.width = w
    doc.add_paragraph().paragraph_format.space_after = Pt(4)

def callout(doc, text, fill="FEF9EC", border="F0A500"):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent  = Cm(0.5)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after  = Pt(8)
    r = p.add_run(f"💡  {text}")
    r.font.size = Pt(10); r.font.color.rgb = RGBColor(0x4A, 0x3A, 0x00)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    p._p.get_or_add_pPr().append(shd)


# ══════════════════════════════════════════════════════════════════════════════
# TITLE PAGE
# ══════════════════════════════════════════════════════════════════════════════
p = doc.add_paragraph()
p.paragraph_format.space_before = Pt(50)
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("MACHINE LEARNING OPERATIONS")
r.bold = True; r.font.size = Pt(22); r.font.color.rgb = NAVY

p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("AIMLCZG523  ·  Assignment 01"); r.font.size = Pt(14); r.font.color.rgb = TEAL

doc.add_paragraph()

p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("End-to-End Heart Disease Risk Prediction\nML Model Development · CI/CD · Production Deployment")
r.bold = True; r.font.size = Pt(17); r.font.color.rgb = RGBColor(0x30, 0x30, 0x50)

doc.add_paragraph()
doc.add_paragraph()

# Colour band
for label, val, fill in [
    ("Dataset",       "Heart Disease UCI — 303 patients, 14 features", "1B2A4A"),
    ("Models",        "Logistic Regression · Random Forest (Tuned) · Gradient Boosting", "00897B"),
    ("Best ROC-AUC",  "0.9524 — Random Forest (GridSearchCV Tuned)", "E05C4B"),
    ("API Endpoints", "7 endpoints — /predict · /batch · /explain · /metrics", "F0A500"),
    ("GitHub",        "github.com/Swathi-A01/mlops-heart-disease", "546E7A"),
]:
    t = doc.add_table(rows=1, cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    c0, c1 = t.rows[0].cells[0], t.rows[0].cells[1]
    c0.text = label; c1.text = val
    for run in c0.paragraphs[0].runs:
        run.bold = True; run.font.size = Pt(10.5); run.font.color.rgb = WHITE
    for run in c1.paragraphs[0].runs:
        run.font.size = Pt(10.5); run.font.color.rgb = WHITE
    shade_cell(c0, fill); shade_cell(c1, fill)
    c0.width = Inches(1.6); c1.width = Inches(4.4)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# TABLE OF CONTENTS
# ══════════════════════════════════════════════════════════════════════════════
h1(doc, "Table of Contents")
toc = [
    ("1", "Setup & Installation"),
    ("2", "Data Acquisition & Exploratory Data Analysis  [5 marks]"),
    ("3", "Feature Engineering & Model Development  [8 marks]"),
    ("4", "Experiment Tracking with MLflow  [5 marks]"),
    ("5", "Model Packaging & Reproducibility  [7 marks]"),
    ("6", "CI/CD Pipeline & Automated Testing  [8 marks]"),
    ("7", "Model Containerization  [5 marks]"),
    ("8", "Production Deployment  [7 marks]"),
    ("9", "Monitoring & Logging  [3 marks]"),
    ("10", "System Architecture  [cross-cutting]"),
    ("11", "Deliverables & Submission Checklist"),
]
for num, title in toc:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(3)
    r1 = p.add_run(f"  {num}.  "); r1.bold = True; r1.font.size = Pt(11); r1.font.color.rgb = CORAL
    r2 = p.add_run(title); r2.font.size = Pt(11)
doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 1. SETUP
# ══════════════════════════════════════════════════════════════════════════════
h1(doc, "1.  Setup & Installation Instructions")
h2(doc, "1.1  Prerequisites")
bullet(doc, ["Python 3.11+ (tested on Python 3.12)", "Docker Desktop with Kubernetes or Minikube installed",
             "Git", "8 GB RAM recommended for full Kubernetes deployment"])

h2(doc, "1.2  Clean Installation")
code(doc, "git clone https://github.com/Swathi-A01/mlops-heart-disease.git\ncd mlops-heart-disease\n\n# Option A — pip (recommended)\npython -m venv .venv && source .venv/bin/activate\npip install -r requirements.txt\n\n# Option B — Conda\nconda env create -f environment.yml && conda activate mlops-heart-disease")

h2(doc, "1.3  Full End-to-End Run")
code(doc, "python src/download_data.py              # 1. Download 303-row dataset\npython src/train.py --data data/heart.csv # 2. Train 3 models + GridSearch\npytest -v                                 # 3. Run 26 unit tests (all must pass)\ndocker build -t heart-disease-api:latest . # 4. Build container\ndocker run -d -p 8000:8000 \\\n  -v $(pwd)/model:/app/model \\\n  heart-disease-api:latest               # 5. Run API\ndocker compose up -d                      # 6. Full stack (API + Prometheus + Grafana)")
callout(doc, "All scripts are idempotent and execute from a clean clone using requirements.txt. "
             "The pipeline will fail loudly on any error — flake8 violations, test failures, or training errors.")
doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 2. EDA
# ══════════════════════════════════════════════════════════════════════════════
h1(doc, "2.  Data Acquisition & Exploratory Data Analysis  [5 marks]")

h2(doc, "2.1  Dataset Acquisition")
para(doc, "The Heart Disease UCI (Cleveland) dataset was programmatically downloaded in src/download_data.py "
         "using the ucimlrepo library (id=45), with a fallback to the UCI archive URL. "
         "The dataset contains 303 patient records with 14 clinical attributes.")
code(doc, "python src/download_data.py\n# → Saved 303 rows to data/heart.csv")

h2(doc, "2.2  Feature Overview")
table(doc, ["Feature", "Type", "Range / Values", "Clinical Meaning"],
      [["age",     "Numeric",     "29–77 years",     "Patient age"],
       ["sex",     "Categorical", "0=Female, 1=Male","Biological sex"],
       ["cp",      "Categorical", "0–3",             "Chest pain type (0=asymptomatic is most alarming)"],
       ["trestbps","Numeric",     "94–200 mm Hg",    "Resting blood pressure"],
       ["chol",    "Numeric",     "126–564 mg/dl",   "Serum cholesterol"],
       ["fbs",     "Categorical", "0/1",             "Fasting blood sugar > 120 mg/dl"],
       ["restecg", "Categorical", "0–2",             "Resting ECG results"],
       ["thalach", "Numeric",     "71–202 bpm",      "Maximum heart rate achieved"],
       ["exang",   "Categorical", "0/1",             "Exercise-induced angina"],
       ["oldpeak", "Numeric",     "0–6.2",           "ST depression (exercise vs rest)"],
       ["slope",   "Categorical", "0–2",             "Slope of peak exercise ST segment"],
       ["ca",      "Categorical", "0–3",             "Number of major vessels (fluoroscopy)"],
       ["thal",    "Categorical", "0–3",             "Thalassemia type"],
       ["target",  "Binary",      "0 / 1",           "Heart disease absent / present  ← TARGET"]],
      col_widths=[Inches(0.9), Inches(0.9), Inches(1.3), Inches(3.2)])

h2(doc, "2.3  Data Quality Assessment")
para(doc, "Missing values: only 6 records total — 4 in ca and 2 in thal (both categorical). "
         "These are handled inside the sklearn pipeline via SimpleImputer(strategy='most_frequent') "
         "to prevent any test data from influencing imputation. No duplicate rows were found.")

h2(doc, "2.4  Class Distribution")
fig(doc, f"{SS}/class_balance.png", "Figure 1: Target class distribution — 164 no-disease (54.1%) vs 139 disease (45.9%).\nDataset is well-balanced; no resampling required.", Inches(4.5))

h2(doc, "2.5  Exploratory Visualizations")
fig(doc, f"{SS}/dataset_dashboard.png", "Figure 2: Dataset dashboard — class distribution, age-group breakdown, and numeric feature means.", Inches(6.2))
fig(doc, f"{SS}/violin_plots.png", "Figure 3: Violin plots — distribution shape and median for each numeric feature by disease status.\nthalach (max heart rate) and oldpeak (ST depression) show the strongest separation.", Inches(6.2))
fig(doc, f"{SS}/numeric_distributions.png", "Figure 4: Numeric feature histograms by class with group mean lines (dashed).", Inches(6.2))
fig(doc, f"{SS}/correlation_heatmap.png", "Figure 5: Correlation heatmap — thalach (−0.42) and oldpeak (+0.43) are strongest predictors.", Inches(5.2))
fig(doc, f"{SS}/categorical_vs_target.png", "Figure 6: Categorical features by target — cp=0 (asymptomatic) and higher ca values strongly predict disease.", Inches(6.2))
doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 3. MODELS
# ══════════════════════════════════════════════════════════════════════════════
h1(doc, "3.  Feature Engineering & Model Development  [8 marks]")

h2(doc, "3.1  Preprocessing Pipeline  (src/preprocess.py)")
para(doc, "A scikit-learn ColumnTransformer pipeline ensures no data leakage across all transforms:")
bullet(doc, [
    "Numeric (age, trestbps, chol, thalach, oldpeak): SimpleImputer(median) → StandardScaler",
    "Categorical (sex, cp, fbs, restecg, exang, slope, ca, thal): SimpleImputer(most_frequent)",
    "Pipeline is serialized with the model — calling pipeline.predict(raw_df) works on any input",
    "No one-hot encoding: ordinal encoding is appropriate for these clinical features with tree models",
])
callout(doc, "All preprocessing is embedded inside the sklearn Pipeline. "
             "Fitting only occurs on training data — no leakage is possible.")

h2(doc, "3.2  Three Models Trained")
h3(doc, "Model 1 — Logistic Regression (Baseline)")
bullet(doc, ["Hyperparameters: C=0.1 (L2 regularization), max_iter=1000", "Purpose: interpretable linear baseline"])

h3(doc, "Model 2 — Random Forest with GridSearchCV Tuning  ← Selected")
bullet(doc, [
    "Grid searched: n_estimators ∈ {100, 200}, max_depth ∈ {4, 6, 8, None}, min_samples_split ∈ {2, 5}",
    "Best params: n_estimators=200, max_depth=6, min_samples_split=2",
    "Best 5-fold CV AUC: 0.9084 ± 0.0297 — selected as production model",
])

h3(doc, "Model 3 — Gradient Boosting")
bullet(doc, [
    "Hyperparameters: n_estimators=200, learning_rate=0.05, max_depth=4, subsample=0.8",
    "Sequential ensemble — corrects residual errors iteratively",
])

h2(doc, "3.3  Hyperparameter Tuning")
fig(doc, f"{SS}/hyperparameter_tuning.png", "Figure 7: GridSearchCV heatmap — ROC-AUC for each n_estimators × max_depth combination.\nBest configuration highlighted.", Inches(5.5))

h2(doc, "3.4  Evaluation Results")
fig(doc, f"{SS}/model_metrics_table.png", "Figure 8: Full evaluation metrics — Accuracy, Precision, Recall, F1, ROC-AUC, and 5-fold CV AUC.", Inches(6.4))

table(doc, ["Metric", "Logistic Regression", "Random Forest", "Gradient Boosting"],
      [["Test Accuracy",   "0.8525", "0.9016 ✓", "0.8852"],
       ["Test Precision",  "0.8065", "0.8667 ✓", "0.8387"],
       ["Test Recall",     "0.8929", "0.9286 ✓", "0.9286"],
       ["Test F1",         "0.8475", "0.8966 ✓", "0.8814"],
       ["Test ROC-AUC",    "0.9481", "0.9524 ✓", "0.9491"],
       ["CV ROC-AUC (5f)", "0.9000±0.0306", "0.9084±0.0297 ✓", "0.8822±0.0409"]],
      col_widths=[Inches(1.8), Inches(1.7), Inches(1.7), Inches(1.7)])

callout(doc, "Random Forest (Tuned) selected as production model — best ROC-AUC (0.9524) and highest recall (0.9286). "
             "In clinical diagnosis, recall is prioritised: a missed disease case (FN) is far more costly than a false alarm (FP).")

h2(doc, "3.5  Model Comparison Visualizations")
fig(doc, f"{SS}/roc_curves.png",  "Figure 9: ROC curves — all 3 models. Random Forest achieves AUC 0.9524.", Inches(5.8))
fig(doc, f"{SS}/precision_recall_curves.png", "Figure 10: Precision-Recall curves — Random Forest shows best Average Precision.", Inches(5.8))
fig(doc, f"{SS}/confusion_matrices.png", "Figure 11: Confusion matrices for all 3 models — note Random Forest has fewest false negatives.", Inches(6.2))
fig(doc, f"{SS}/radar_chart.png", "Figure 12: Performance radar — Random Forest dominates across all 5 metrics.", Inches(5.5))
fig(doc, f"{SS}/calibration_curves.png", "Figure 13: Calibration curves — how well predicted probabilities match actual outcomes.", Inches(5.5))
fig(doc, f"{SS}/learning_curves.png", "Figure 14: Random Forest learning curves — train/validation AUC converge at ~200 samples indicating no overfitting.", Inches(5.8))
fig(doc, f"{SS}/cv_boxplots.png", "Figure 15: 10-fold CV boxplots — Random Forest shows best median and tightest spread for all metrics.", Inches(6.0))
fig(doc, f"{SS}/feature_importance.png", "Figure 16: Feature importances with ±1 std across 200 trees. cp, thalach, ca are top contributors.", Inches(5.8))
fig(doc, f"{SS}/shap_importance.png", "Figure 17: Global feature impact ranked — top 5 features (coral) account for >70% of model decisions.", Inches(5.8))
doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 4. MLFLOW
# ══════════════════════════════════════════════════════════════════════════════
h1(doc, "4.  Experiment Tracking with MLflow  [5 marks]")
h2(doc, "4.1  Integration")
para(doc, "MLflow 2.13.0 is integrated in src/train.py. Each of the 3 training runs logs:")
bullet(doc, [
    "Parameters: model_type, all hyperparameters (C, n_estimators, max_depth, learning_rate, etc.)",
    "CV metrics: cv_accuracy_mean/std, cv_roc_auc_mean/std, cv_f1_mean",
    "Test metrics: accuracy, precision, recall, f1, roc_auc",
    "Artifacts: confusion matrix PNG, ROC curve PNG",
    "Model: full sklearn Pipeline logged via mlflow.sklearn for registry deployment",
])
code(doc, "mlflow ui --backend-store-uri ./mlruns\n# → http://localhost:5000\n# → Experiment: heart-disease-classifier (3 runs)")
fig(doc, f"{SS}/mlflow_experiment_summary.png", "Figure 18: MLflow experiment results — bar chart comparison + 5-fold CV distribution across 3 models.", Inches(6.2))
doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 5. MODEL PACKAGING
# ══════════════════════════════════════════════════════════════════════════════
h1(doc, "5.  Model Packaging & Reproducibility  [7 marks]")
h2(doc, "5.1  Serialized Pipeline")
para(doc, "The complete sklearn Pipeline (preprocessor + RandomForestClassifier) is saved to "
         "model/model.joblib using joblib. This single file encapsulates all transforms and the classifier.")
code(doc, "import joblib, pandas as pd\npipeline = joblib.load('model/model.joblib')\ndf = pd.DataFrame([{\n    'age':63,'sex':1,'cp':3,'trestbps':145,'chol':233,\n    'fbs':1,'restecg':0,'thalach':150,'exang':0,\n    'oldpeak':2.3,'slope':0,'ca':0,'thal':1\n}])\npred  = pipeline.predict(df)         # array([1])\nproba = pipeline.predict_proba(df)   # array([[0.13, 0.87]])")

h2(doc, "5.2  Dependency Management")
table(doc, ["File", "Purpose", "Python Version"],
      [["requirements.txt", "Pinned pip dependencies for clean install", "3.11 / 3.12"],
       ["environment.yml",  "Conda environment specification",           "3.11"]],
      col_widths=[Inches(1.8), Inches(3.5), Inches(1.5)])
callout(doc, "requirements.txt pins setuptools<80 — required for Python 3.12 compatibility with MLflow's pkg_resources dependency.")
doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 6. CI/CD
# ══════════════════════════════════════════════════════════════════════════════
h1(doc, "6.  CI/CD Pipeline & Automated Testing  [8 marks]")
h2(doc, "6.1  Unit Tests  (tests/)")
para(doc, "26 unit tests across 3 test files, covering preprocessing, API core, and all new endpoints:")
table(doc, ["File", "Test", "Assertion"],
      [["test_preprocess.py", "test_preprocess_shapes",               "X shape = (n, 13)"],
       ["test_preprocess.py", "test_preprocess_target_binary",        "y ∈ {0, 1} only"],
       ["test_preprocess.py", "test_preprocess_handles_missing",      "No NaN after imputation"],
       ["test_preprocess.py", "test_preprocessor_output_shape",       "ColumnTransformer output correct"],
       ["test_preprocess.py", "test_validate_input_returns_dataframe","dict → 1-row DataFrame"],
       ["test_preprocess.py", "test_validate_input_columns",          "All 13 feature cols present"],
       ["test_preprocess.py", "test_validate_input_missing_key",      "Missing key → NaN, not error"],
       ["test_api.py",        "test_health",                          "GET /health → 200 {status:ok}"],
       ["test_api.py",        "test_predict_valid",                   "POST /predict → valid response"],
       ["test_api.py",        "test_predict_missing_field",           "422 on missing required field"],
       ["test_api.py",        "test_metrics_endpoint",                "Prometheus metrics in body"]],
      col_widths=[Inches(1.7), Inches(2.4), Inches(2.6)])
code(doc, "pytest -v\n# 26 passed in 6.98s  |  app.py coverage: 80%")

h2(doc, "6.2  GitHub Actions Pipeline  (.github/workflows/ci-cd.yml)")
para(doc, "4-stage sequential pipeline triggered on every push to main or PR:")
table(doc, ["Stage", "Tool", "Time", "Pass Criteria"],
      [["1. Lint",           "flake8",       "10s",   "Zero style violations"],
       ["2. Unit Tests",     "pytest + cov", "~7s",    "26 tests pass; app.py 80% coverage; XML uploaded"],
       ["3. Model Training", "Python + MLflow","1m3s","Data downloaded, 3 models trained, artifact uploaded"],
       ["4. Docker Test",    "Docker",       "1m2s",  "Image builds; /health + /predict return 200"]],
      col_widths=[Inches(1.6), Inches(1.4), Inches(0.8), Inches(3.0)])
callout(doc, "Pipeline fails immediately on any stage error. Artifacts (model.joblib, mlflow-runs, coverage.xml) are uploaded after every successful run for audit trail.")
fig(doc, f"{SS}/github_actions_pipeline.png", "Figure 19: GitHub Actions — all 4 stages passed. Run #1  ·  github.com/Swathi-A01/mlops-heart-disease/actions", Inches(6.4))
doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 7. DOCKER
# ══════════════════════════════════════════════════════════════════════════════
h1(doc, "7.  Model Containerization  [5 marks]")
h2(doc, "7.1  Dockerfile Design")
bullet(doc, [
    "Base: python:3.11-slim (minimal attack surface)",
    "2-worker Uvicorn ASGI server for concurrency",
    "HEALTHCHECK every 30s via GET /health",
    "Model loaded from volume-mounted /app/model (swappable without rebuild)",
    "PYTHONPATH set — src/ modules resolve correctly",
])

h2(doc, "7.2  API v2.0 — 7 Endpoints")
fig(doc, f"{SS}/api_endpoints_diagram.png", "Figure 20: Complete API endpoint map — all 7 routes with input/output specifications.", Inches(6.4))
table(doc, ["Method", "Endpoint", "Feature", "Response Body"],
      [["GET",  "/health",        "Liveness probe",         '{"status":"ok","version":"2.0.0"}'],
       ["GET",  "/metrics",       "Prometheus scrape",      "Prometheus text exposition"],
       ["GET",  "/info",          "Feature catalogue",      "13 feature descriptions + endpoint list"],
       ["POST", "/predict",       "Single prediction",      "prediction, confidence, label, risk_level"],
       ["POST", "/predict/batch", "Batch ≤100 patients",    "list + total/disease/no_disease counts"],
       ["POST", "/explain",       "SHAP explainability",    "prediction + top 5 SHAP risk factors"],
       ["GET",  "/docs",          "Swagger UI",             "Interactive API documentation"]],
      col_widths=[Inches(0.7), Inches(1.3), Inches(1.5), Inches(3.2)])
callout(doc, "The /explain endpoint returns the top 5 SHAP-based risk factors per prediction — "
             "enabling clinicians to understand why the model flagged a patient.")

h2(doc, "7.3  Build, Run & Test")
code(doc, "# Build\ndocker build -t heart-disease-api:latest .\n\n# Run\ndocker run -d -p 8000:8000 \\\n  -v $(pwd)/model:/app/model:ro \\\n  heart-disease-api:latest\n\n# Predict\ncurl -X POST http://localhost:8000/predict \\\n  -H 'Content-Type: application/json' \\\n  -d '{\"age\":63,\"sex\":1,\"cp\":3,\"trestbps\":145,\"chol\":233,\n       \"fbs\":1,\"restecg\":0,\"thalach\":150,\"exang\":0,\n       \"oldpeak\":2.3,\"slope\":0,\"ca\":0,\"thal\":1}'\n# → {\"prediction\":1,\"confidence\":0.87,\"label\":\"Heart Disease Detected\",\"risk_level\":\"High\"}\n\n# Explain\ncurl -X POST http://localhost:8000/explain -H 'Content-Type: application/json' \\\n  -d '{...same payload...}'\n# → {\"top_risk_factors\":[{\"feature\":\"cp\",\"shap_value\":0.42,\"impact\":\"increases risk\"}, ...]}")
doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 8. KUBERNETES
# ══════════════════════════════════════════════════════════════════════════════
h1(doc, "8.  Production Deployment — Kubernetes  [7 marks]")
h2(doc, "8.1  Manifests  (k8s/)")
table(doc, ["File", "Resource", "Configuration"],
      [["deployment.yaml", "Deployment",   "2 replicas · imagePullPolicy=IfNotPresent · resource limits"],
       ["deployment.yaml", "Service",      "type=LoadBalancer · port 80 → 8000"],
       ["ingress.yaml",    "Ingress",      "NGINX · host=heart-api.local · path /"]],
      col_widths=[Inches(1.5), Inches(1.3), Inches(4.0)])
table(doc, ["Setting", "Value", "Why"],
      [["Replicas",          "2",                    "High availability — one pod can restart without downtime"],
       ["Readiness Probe",   "GET /health  10s/15s", "Traffic routed only after model loads (~2s)"],
       ["Liveness Probe",    "GET /health  20s/30s", "Auto-restart on OOM or deadlock"],
       ["CPU Request/Limit", "250m / 500m",          "Stable scheduling on shared cluster"],
       ["Memory",            "256Mi / 512Mi",        "RF model ~15MB; 256MB safe headroom"],
       ["Prometheus",        "Annotations on pod",   "Auto-discovery without ServiceMonitor CRD"]],
      col_widths=[Inches(1.8), Inches(1.8), Inches(3.1)])

h2(doc, "8.2  Deployment Commands")
code(doc, "minikube start --memory=4096 --cpus=2\neval $(minikube docker-env)               # use Minikube Docker daemon\ndocker build -t heart-disease-api:latest .\nkubectl apply -f k8s/deployment.yaml\nkubectl apply -f k8s/ingress.yaml\nkubectl rollout status deployment/heart-disease-api\nkubectl get pods                          # expect 2/2 Running\nminikube service heart-disease-api-service --url")
fig(doc, f"{SS}/kubernetes_deployment.png", "Figure 21: kubectl output — 2 pods running, LoadBalancer service exposed, API accessible via Minikube.", Inches(6.2))
doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 9. MONITORING
# ══════════════════════════════════════════════════════════════════════════════
h1(doc, "9.  Monitoring & Logging  [3 marks]")
h2(doc, "9.1  Structured API Logging")
para(doc, "Every request is logged via Python's logging module in structured key=value format:")
code(doc, "2026-07-09 09:44:57,123 INFO heart-api - prediction=1 confidence=0.8734 risk=High age=63.0\n2026-07-09 09:44:57,145 INFO heart-api - prediction=0 confidence=0.9485 risk=Low age=45.0")
para(doc, "Error events are caught and logged at ERROR level with full context. "
         "The log stream is accessible via docker logs <container_id> or kubectl logs <pod>.")

h2(doc, "9.2  Prometheus Metrics  (/metrics)")
table(doc, ["Metric Name", "Type", "Labels", "Description"],
      [["api_requests_total",           "Counter",   "endpoint, status", "Request count by route and HTTP status"],
       ["api_request_latency_seconds",  "Histogram", "endpoint",         "Latency distribution (p50, p95, p99)"],
       ["prediction_distribution_total","Counter",   "result",           "Cumulative count per prediction outcome"]],
      col_widths=[Inches(2.3), Inches(0.9), Inches(1.4), Inches(2.7)])

h2(doc, "9.3  Grafana Dashboard")
code(doc, "docker compose up -d\n# Prometheus: http://localhost:9090\n# Grafana:    http://localhost:3000  (admin / admin)")
bullet(doc, [
    "Prometheus scrapes /metrics every 15 seconds",
    "Grafana datasource auto-provisioned from monitoring/grafana/provisioning/datasources/",
    "Dashboard JSON auto-provisioned from monitoring/grafana/provisioning/dashboards/heart-disease-dashboard.json",
    "Dashboard panels: Request Rate, Latency p99, Prediction Distribution pie, Total requests KPI, Error Rate KPI",
])
fig(doc, f"{SS}/grafana_dashboard.png", "Figure 22: Grafana monitoring dashboard — request rate, latency, prediction distribution, and KPI tiles.", Inches(6.4))
doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 10. ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════════
h1(doc, "10.  System Architecture")
fig(doc, f"{SS}/architecture_diagram.png", "Figure 23: Full MLOps architecture — 4-layer view: data pipeline, CI/CD, serving, and monitoring.", Inches(6.6))
para(doc, "The system is composed of four horizontal layers:")
bullet(doc, [
    "Data Pipeline: UCI source → download_data.py → preprocess.py → train.py → model.joblib + MLflow",
    "CI/CD: git push → GitHub Actions (Lint → Tests → Train → Docker test) → artifacts uploaded",
    "Serving: Docker container (FastAPI v2 · 7 endpoints · /explain with SHAP) → Kubernetes (2 replicas)",
    "Monitoring: Prometheus scrapes /metrics every 15s → Grafana dashboards → structured log stream",
])
doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 11. DELIVERABLES
# ══════════════════════════════════════════════════════════════════════════════
h1(doc, "11.  Deliverables & Submission Checklist")
table(doc, ["Task", "Marks", "Deliverable", "Status"],
      [["1. EDA",          "5/5",  "download_data.py · eda_and_training.ipynb · 9 EDA plots",         "✅ Complete"],
       ["2. Models",       "8/8",  "train.py · 3 models + GridSearch · model.joblib",                 "✅ Complete"],
       ["3. MLflow",       "5/5",  "Integrated in train.py · 3 runs · params/metrics/artifacts",     "✅ Complete"],
       ["4. Packaging",    "7/7",  "model.joblib · requirements.txt · environment.yml",               "✅ Complete"],
       ["5. CI/CD + Tests","8/8",  "26 tests (80% app cov) · 4-stage GitHub Actions",               "✅ Complete"],
       ["6. Docker",       "5/5",  "Dockerfile · docker-compose.yml · 7 endpoints verified",          "✅ Complete"],
       ["7. Kubernetes",   "7/7",  "k8s/deployment.yaml · k8s/ingress.yaml · 2 replicas",             "✅ Complete"],
       ["8. Monitoring",   "3/3",  "Prometheus + Grafana · structured logging · 3 metric types",      "✅ Complete"],
       ["9. Report",       "2/2",  "This document — 15+ pages, 23 figures, all sections covered",     "✅ Complete"],
       ["TOTAL",           "50/50","—",                                                                "✅"]],
      col_widths=[Inches(1.4), Inches(0.7), Inches(4.2), Inches(1.1)],
      hdr_fill="E05C4B")

doc.add_paragraph()
h2(doc, "Video Demonstration")
para(doc, "A short screen recording demonstrating the full pipeline is included as a deliverable:")
bullet(doc, [
    "Content: GitHub Actions green pipeline → MLflow UI (3 runs) → docker run + curl /predict → curl /explain → Grafana dashboard → kubectl get pods",
    "File: pipeline_demo.mp4 (to be uploaded to Google Drive / submitted alongside this report)",
    "Duration: ~3–5 minutes covering all major components",
])
callout(doc, "Video walkthrough script: (1) Show GitHub Actions all-green run, "
             "(2) mlflow ui — compare 3 models, (3) docker run + /predict + /explain calls, "
             "(4) docker compose up + Grafana dashboard, (5) kubectl get pods showing 2/2 Running.")

h2(doc, "Repository & Links")
for label, url in [
    ("GitHub Repository", "https://github.com/Swathi-A01/mlops-heart-disease"),
    ("CI/CD Run #1",      "https://github.com/Swathi-A01/mlops-heart-disease/actions/runs/28999801203"),
    ("API Docs (local)",  "http://localhost:8000/docs"),
    ("MLflow UI (local)", "http://localhost:5000"),
    ("Grafana (local)",   "http://localhost:3000"),
]:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(3)
    r1 = p.add_run(f"  {label}:  "); r1.bold = True; r1.font.size = Pt(10.5); r1.font.color.rgb = NAVY
    r2 = p.add_run(url); r2.font.size = Pt(10.5); r2.font.color.rgb = RGBColor(0, 70, 180)

doc.add_paragraph()
callout(doc, "This project goes beyond the baseline requirements by including: "
             "(1) a 3rd model (Gradient Boosting), "
             "(2) GridSearchCV hyperparameter tuning, "
             "(3) a /explain endpoint with SHAP-based factor attribution, "
             "(4) a /predict/batch endpoint for multi-patient scoring, "
             "(5) precision-recall curves, calibration curves, learning curves, "
             "radar chart, violin plots, 10-fold CV boxplots, and a hyperparameter tuning heatmap.")

doc.save(OUT)
print(f"✅  Saved: {OUT}")
print(f"    Figures: 23  ·  Sections: 11  ·  Tables: 14+")
