"""Generate the project report and defence Q&A sheet (Word .docx) from docs/metrics_dev_only_cv.json."""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
OUT = Path(__file__).resolve().parent
metrics = json.loads((ROOT / "docs" / "metrics_dev_only_cv.json").read_text(encoding="utf-8"))

DARK = RGBColor(0x16, 0x1B, 0x25)
RED = RGBColor(0xB5, 0x12, 0x1F)
GREY = RGBColor(0x55, 0x55, 0x55)


def style_doc(doc: Document):
    for section in doc.sections:
        section.top_margin = Inches(0.65)
        section.bottom_margin = Inches(0.65)
        section.left_margin = Inches(0.8)
        section.right_margin = Inches(0.8)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10)
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.line_spacing = 1.08
    for name, size, color in [
        ("Heading 1", 14, RED), ("Heading 2", 11.5, DARK), ("Heading 3", 10.5, DARK),
    ]:
        style = doc.styles[name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = color
        style.paragraph_format.space_before = Pt(10)
        style.paragraph_format.space_after = Pt(4)


def para(doc, text, bold=False, italic=False, size=None, color=None, align=None, space_after=None):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    if size:
        run.font.size = Pt(size)
    if color:
        run.font.color.rgb = color
    if align:
        p.alignment = align
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    return p


def rich(doc, parts, style=None, size=None):
    p = doc.add_paragraph(style=style)
    for text, bold in parts:
        run = p.add_run(text)
        run.bold = bold
        if size:
            run.font.size = Pt(size)
    return p


def bullet(doc, text, bold_prefix=None):
    p = doc.add_paragraph(style="List Bullet")
    if bold_prefix:
        run = p.add_run(bold_prefix)
        run.bold = True
        p.add_run(text)
    else:
        p.add_run(text)
    p.paragraph_format.space_after = Pt(2)
    return p


def shade(cell, hex_color: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def table(doc, headers, rows, widths=None, caption=None, font_size=9):
    if caption:
        para(doc, caption, bold=True, size=9.5, color=DARK, space_after=2)
    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = tbl.rows[0].cells
    for i, text in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        run = p.add_run(str(text))
        run.bold = True
        run.font.size = Pt(font_size)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        shade(hdr[i], "161B25")
    for r_idx, row in enumerate(rows):
        cells = tbl.add_row().cells
        for i, text in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            run = p.add_run(str(text))
            run.font.size = Pt(font_size)
            if r_idx % 2 == 1:
                shade(cells[i], "F2F4F7")
    if widths:
        for row in tbl.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return tbl


def figure(doc, path: Path, caption: str, width=4.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(1)
    p.add_run().add_picture(str(path), width=Inches(width))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap.add_run(caption)
    run.italic = True
    run.font.size = Pt(8.5)
    run.font.color.rgb = GREY
    cap.paragraph_format.space_after = Pt(6)


def note_box(doc, text, fill="FDF1DC"):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.rows[0].cells[0]
    shade(cell, fill)
    cell.text = ""
    run = cell.paragraphs[0].add_run(text)
    run.font.size = Pt(9.5)
    run.bold = True
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


# ---------------------------------------------------------------- REPORT ----
def build_report():
    doc = Document()
    style_doc(doc)

    # Title block (compact, no separate cover page)
    para(doc, "Supervised Machine Learning Project", bold=True, size=10.5, color=GREY,
         align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
    para(doc, "Lung Cancer Risk Prediction from Patient Surveys", bold=True, size=22, color=RED,
         align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4)
    para(doc, "A leakage-free Random Forest pipeline with calibrated probabilities, "
              "cost-aware threshold analysis, SHAP explanations and an interactive bilingual demo",
         italic=True, size=10.5, color=DARK, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=6)
    para(doc, "Students: Mohammed Adel & Reda Karam  |  Programme: Biomedical Informatics  |  December 2026",
         size=10, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8)
    note_box(doc,
             "Scope statement: this is an educational data-science project on a public survey dataset. "
             "It is not a medical device, has not been clinically validated, and must never replace "
             "a physician's assessment. The survey contains only 276 unique patients and its label "
             "is closely tied to the self-reported symptom count, so the results are a methodological "
             "demonstration rather than clinical evidence.")
    para(doc,
         "Team contributions: Mohammed Adel handled the original project's data preprocessing "
         "and cleaning, and machine-learning model development. Reda Karam handled the remaining "
         "original project tasks. Subsequent security, privacy, evaluation and automated-test "
         "improvements in this fork are documented separately in CONTRIBUTORS.md.",
         size=9, color=GREY)

    # 1 Abstract + Introduction
    doc.add_heading("1. Abstract", level=1)
    para(doc,
         "This project builds a binary classifier that estimates the probability of lung cancer from "
         "a 15-item patient survey (age, gender, smoking and 12 other risk factors/symptoms). After "
         "removing 33 duplicate rows, 276 unique patients remain with a strongly imbalanced target "
         "(238 cancer, 38 healthy; 86%/14%). The data was split once into stratified training, "
         "validation and test sets (193/41/42 patients) before any preprocessing that could leak "
         "information. Five models were compared with stratified 10-fold cross-validation on the "
         "development set (train + validation; 234 patients), while the 42-patient test set was held "
         "out for final evaluation. A Random Forest was "
         "tuned with grid search, and a controlled ablation showed that resampling (SMOTE or class "
         "weights) does not improve F1, so the imbalance is handled at decision time instead. "
         "Probabilities were calibrated with isotonic regression (selected by validation Brier "
         "score), and the decision threshold was tuned on the validation split only (0.424). On the "
         "untouched 42-patient test set the final model achieves 95.2% accuracy, 94.7% precision, "
         "100% recall (no missed cancer), 66.7% specificity, F1 97.3%, ROC-AUC 1.000 and Brier "
         "0.030. Because the test set is small, repeated 5×5 cross-validation reports mean and fold "
         "standard deviation (ROC-AUC 0.943 ± 0.037); this is descriptive fold variability, not a "
         "confidence interval. Test-set bootstrap intervals are reported separately. SHAP values "
         "explain raw Random Forest outputs, not additive contributions to the calibrated probability. "
         "A medical-cost analysis shows how the threshold would move if a "
         "missed cancer is weighted 1–20× a false alarm, and the two test errors are analysed openly. "
         "The results are delivered as a Jupyter notebook, a reproducible training script, and an "
         "interactive Streamlit application with Arabic/English support, an animated risk gauge, per-case "
         "PDF reports, a case log with comparison and aggregate statistics, and a dedicated "
         "'when the model fails' screen.")

    doc.add_heading("2. Introduction and Problem Definition", level=1)
    doc.add_heading("2.1 Background", level=2)
    para(doc,
         "Lung cancer is a leading cause of cancer-related death worldwide. Survival depends heavily "
         "on early detection: five-year survival is much higher when the disease is localised than "
         "when it has metastasised. Any inexpensive, non-invasive signal that flags high-risk "
         "patients for further investigation therefore has practical value. A short questionnaire "
         "about demographics, lifestyle and symptoms is one such signal.")
    doc.add_heading("2.2 Problem statement", level=2)
    para(doc,
         "Given a patient's gender, age and 13 binary lifestyle/symptom indicators (smoking, yellow "
         "fingers, anxiety, peer pressure, chronic disease, fatigue, allergy, wheezing, alcohol "
         "consumption, coughing, shortness of breath, swallowing difficulty, chest pain), predict "
         "whether the patient has lung cancer. The output is a calibrated probability together with "
         "a binary decision obtained by comparing the probability to a threshold.")
    doc.add_heading("2.3 Why the problem is imbalanced", level=2)
    para(doc,
         "Only about 14% of the patients are healthy, so a trivial model that always predicts "
         "'cancer' already achieves 85.7% (test) / 86.3% (development-CV mean) accuracy. Accuracy alone is therefore "
         "not sufficient to judge model performance. The project reports recall (sensitivity) "
         "first, because a false negative is a missed cancer patient, and supports it with "
         "precision, F1, specificity, balanced accuracy, the confusion matrix, ROC/PR curves and AUC.")
    doc.add_heading("2.4 Objectives", level=2)
    for text in [
        "Build a leakage-free pipeline from raw survey data to a calibrated model, comparing "
        "candidate algorithms fairly with cross-validation and a dummy baseline.",
        "Investigate class imbalance with an ablation study and tune the decision threshold on a "
        "separate validation split before a single test evaluation.",
        "Quantify uncertainty with repeated cross-validation and bootstrap confidence intervals, "
        "explain predictions with SHAP, and analyse the model's failures honestly.",
        "Deliver an interactive bilingual demo with PDF reports, case log and error analysis.",
    ]:
        bullet(doc, text)
    para(doc,
         "Scope and honesty: the dataset is a survey, not imaging or laboratory data. It is small "
         "(276 unique patients) and the label is almost a function of the reported symptom count. "
         "These properties are documented throughout the report and in the application instead of "
         "being hidden; they are also the main reason the project is framed as a methodological "
         "demonstration rather than a clinical tool.")

    # 3 Dataset
    doc.add_heading("3. Dataset Collection", level=1)
    para(doc,
         "The dataset is the public Kaggle 'Lung Cancer' survey dataset "
         "(mysarahmadbhat/lung-cancer), downloaded from the Kaggle website, a trusted public "
         "repository. It contains 309 rows and 16 columns: GENDER, AGE, LUNG_CANCER (target) and "
         "13 questionnaire items. All patients answered the survey; there are no missing values.")
    table(doc,
          ["Column group", "Columns", "Type / values"],
          [
              ["Patient", "GENDER, AGE", "Male/Female; integer age (21–87)"],
              ["Target", "LUNG_CANCER", "YES (cancer) / NO"],
              ["Risk factors & symptoms", "SMOKING, YELLOW_FINGERS, ANXIETY, PEER_PRESSURE, "
               "CHRONIC_DISEASE, FATIGUE, ALLERGY, WHEEZING, ALCOHOL_CONSUMING, COUGHING, "
               "SHORTNESS_OF_BREATH, SWALLOWING_DIFFICULTY, CHEST_PAIN",
               "Yes/No originally coded as 2/1; recoded to 1/0"],
          ],
          widths=[1.3, 3.2, 2.2],
          caption="Table 1. Dataset schema (309 raw rows, 16 columns).")
    para(doc,
         "After removing 33 exact duplicate rows, 276 unique patients remain: 238 with cancer and "
         "38 healthy. Deduplication is essential because the raw file over-represents some answer "
         "patterns; keeping duplicates would place identical patients in both training and test "
         "sets and inflate the scores. No patient identifiers are present, so deduplication relies "
         "on identical rows; near-duplicate patients may remain. The label distribution and the "
         "relationship between symptom count and diagnosis are shown in Figure 1.")

    # 4 Preprocessing
    doc.add_heading("4. Data Preprocessing", level=1)
    for prefix, text in [
        ("Column normalisation: ", "column names are stripped of whitespace and the five names "
         "containing spaces are renamed to underscore form (e.g., CHRONIC DISEASE → CHRONIC_DISEASE)."),
        ("Target and gender encoding: ", "LUNG_CANCER is mapped to YES=1, NO=0; GENDER to M=1, F=0."),
        ("Binary recoding: ", "the 13 questionnaire items were originally coded 2 (Yes) / 1 (No); "
         "they are shifted to 1 / 0 so that models and SHAP treat them as standard binary indicators."),
        ("Feature engineering: ", "SYMPTOM_COUNT = sum of the 13 binary indicators. It is computed "
         "before splitting from the input features only (never from the label), so it introduces no leakage."),
        ("Leakage control: ", "duplicates are removed first, the splits are created next, and every "
         "later transformation (scaling, resampling, calibration, threshold tuning) is fitted on the "
         "training split or inside cross-validation folds only."),
        ("No synthetic data: ", "no SMOTE rows or fabricated patients are added to the final dataset; "
         "resampling was tested only as an ablation inside CV folds."),
    ]:
        bullet(doc, text, bold_prefix=prefix)
    para(doc,
         "Exploratory analysis reveals the single most important property of this dataset: the "
         "diagnosis is almost determined by how many symptoms a patient reports (Figure 1). No "
         "patient reports fewer than two symptoms, healthy patients cluster at low symptom counts, "
         "and the cancer group occupies the higher counts. A Random Forest using only the symptom "
         "count already reaches ROC-AUC 0.946 in 10-fold CV, nearly as high as the full feature "
         "set. This is a property of the public survey, not an artefact of the model, and it shapes "
         "both the interpretation and the limitations of the project.")
    figure(doc, ASSETS / "eda_symptom_count.png",
           "Figure 1. Distribution of reported symptom count by diagnosis after deduplication "
           "(0 and 1 symptoms never occur).", width=4.5)

    # 5 Splitting
    doc.add_heading("5. Splitting the Dataset", level=1)
    para(doc,
         "The 276 unique patients are divided once with a stratified 70/15/15 split using a fixed "
         "random seed (42): 193 patients for training, 41 for validation, and 42 for testing. "
         "Stratification preserves the cancer/healthy ratio in each subset. The test set is locked "
         "away and used only once, after every modelling decision has been made.")
    table(doc,
          ["Subset", "Patients", "Cancer", "Healthy", "Used for"],
          [
              ["Training", "193", "166", "27", "Model fitting, grid search, calibration, SHAP background"],
              ["Validation", "41", "36", "5", "Calibration choice, threshold tuning, cost analysis"],
              ["Test", "42", "36", "6", "Single final evaluation only"],
          ],
          widths=[1.1, 0.9, 0.8, 0.9, 3.0],
          caption="Table 2. Stratified 70/15/15 split.")
    para(doc,
         "Why three subsets? The probability threshold is a model decision like any other "
         "hyper-parameter. Tuning it on the test set would leak test information into the reported "
         "metrics. Tuning it on the validation split and then reporting on the untouched test set "
         "keeps the final numbers honest. The validation set is also used to compare calibration "
         "methods (raw vs sigmoid vs isotonic) by Brier score, and to run the medical-cost analysis.")

    # 6 Modeling
    doc.add_heading("6. Model Building and Training", level=1)
    doc.add_heading("6.1 Algorithm comparison (10-fold CV)", level=2)
    para(doc,
         "Four classifiers plus a dummy baseline were compared with stratified 10-fold "
         "cross-validation on the development set (the 193 training and 41 validation patients; "
         "234 total). The 42-patient test set was excluded from model comparison and reserved for "
         "the final evaluation. Logistic Regression is included as the classic "
         "linear baseline (matches the instructor's suggested list), alongside K-Nearest "
         "Neighbours and a Random Forest (also from the suggested list); Gradient Boosting and "
         "the DummyClassifier are added as stronger and weaker reference points.")
    comp = metrics["model_comparison_cv"]
    rows = []
    for name, v in comp.items():
        rows.append([
            name,
            f"{v['accuracy']['mean']:.3f}",
            f"{v['precision']['mean']:.3f}",
            f"{v['recall']['mean']:.3f}",
            f"{v['f1']['mean']:.3f}",
            f"{v['roc_auc']['mean']:.3f} ± {v['roc_auc']['std']:.3f}",
        ])
    table(doc, ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC (mean ± std)"], rows,
          widths=[1.7, 0.8, 0.8, 0.7, 0.7, 1.5],
          caption="Table 3. 10-fold cross-validation comparison on the development set (train + validation).")
    para(doc,
         "The Dummy classifier scores 86.3% mean development-CV accuracy but has ROC-AUC 0.5 and recall for the healthy "
         "class equal to zero — it never identifies a healthy patient. This is why accuracy is not "
         "used as the headline metric. Random Forest and Gradient Boosting lead on AUC/F1, and the "
         "Random Forest was selected for tuning because it combines top performance with "
         "feature-importance and SHAP support. A symptom-count-only Random Forest reaches AUC "
         "0.946, confirming that most of the signal lives in SYMPTOM_COUNT.")
    figure(doc, ASSETS / "model_comparison.png",
           "Figure 2. Model comparison (10-fold CV on development data; ROC-AUC with standard-deviation error bars and F1).",
           width=4.4)

    doc.add_heading("6.2 Hyper-parameter tuning", level=2)
    para(doc,
         "A GridSearchCV over 200/400 trees, max depth {None, 3, 4, 6}, min samples per leaf "
         "{1, 2, 4} and max features {sqrt, 0.7} was run on the training split only (5-fold "
         "stratified CV, scoring = ROC-AUC). The best configuration was "
         "n_estimators=200, max_depth=3, min_samples_leaf=1, max_features=0.7 — a deliberately "
         "shallow forest that limits overfitting on 193 patients. This configuration is used in "
         "all subsequent experiments.")

    doc.add_heading("6.3 Balancing ablation", level=2)
    para(doc,
         "Instead of assuming that resampling helps on an 86/14 imbalance, three strategies were "
         "compared with 10-fold CV, with SMOTE applied inside each training fold only:")
    ablation = metrics["balancing_ablation_cv"]
    rows = [[name, f"{v['roc_auc']['mean']:.3f}", f"{v['f1']['mean']:.3f}",
             f"{v['recall']['mean']:.3f}", f"{v['accuracy']['mean']:.3f}"]
            for name, v in ablation.items()]
    table(doc, ["Strategy", "ROC-AUC", "F1", "Recall", "Accuracy"], rows,
          widths=[2.0, 1.0, 1.0, 1.0, 1.0],
          caption="Table 4. Balancing ablation (10-fold CV, resampling inside folds).")
    para(doc,
         "Plain training wins on F1 (0.959) and AUC (0.956); SMOTE lowers F1 (0.937) and "
         "class weighting lowers F1 (0.906). The final model therefore uses no resampling, and "
         "the imbalance is handled at decision time by choosing a threshold on the validation split "
         "that protects recall.")

    doc.add_heading("6.4 Probability calibration", level=2)
    para(doc,
         "Random Forests tend to push predicted probabilities away from 0 and 1, so three options "
         "were compared on the validation split: raw probabilities, Platt scaling (sigmoid), and "
         "isotonic regression. Calibrators were fitted on the training split with internal 5-fold "
         "cross-validation (CalibratedClassifierCV) and then scored on validation Brier loss "
         "(lower is better): raw 0.0333, sigmoid 0.0328, isotonic 0.0323. Isotonic regression was "
         "selected and applied to the final model; the uncalibrated forest is kept separately for "
         "SHAP, because TreeExplainer requires the tree ensemble itself.")

    doc.add_heading("6.5 Repeated 5×5 cross-validation", level=2)
    rep = metrics["repeated_cv_5x5"]
    rows = [[name, f"{rep[k]['mean']:.3f}", f"{rep[k]['std']:.3f}"]
            for k, name in [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
                            ("f1", "F1"), ("roc_auc", "ROC-AUC"), ("balanced_accuracy", "Balanced accuracy")]]
    table(doc, ["Metric", "Mean", "Std (fold variability)"], rows, widths=[1.8, 1.3, 2.0],
          caption="Table 5. RepeatedStratifiedKFold (5 folds × 5 repeats = 25 fits) on development data.")
    para(doc,
         "A single train/test split on 276 patients is noisy. Repeating 5-fold CV five times provides "
         "a descriptive view of fold-to-fold variability: ROC-AUC 0.943 ± 0.037, F1 0.957 ± 0.015, "
         "recall 0.964 ± 0.027, and balanced accuracy 0.823 ± 0.074. These standard deviations are "
         "not confidence intervals: repeated CV folds overlap and are not independent observations.")

    # 7 Evaluation
    doc.add_heading("7. Model Evaluation", level=1)
    doc.add_heading("7.1 Final hold-out test evaluation", level=2)
    test = metrics["test_at_best_f1"]
    rows = [
        ["Accuracy", f"{test['accuracy'] * 100:.1f}%"],
        ["Precision", f"{test['precision'] * 100:.1f}%"],
        ["Recall (sensitivity)", f"{test['recall'] * 100:.1f}% (0 missed cancers)"],
        ["Specificity", f"{test['specificity'] * 100:.1f}% (4 of 6 healthy cleared)"],
        ["F1-score", f"{test['f1'] * 100:.1f}%"],
        ["Balanced accuracy", f"{test['balanced_accuracy'] * 100:.1f}%"],
        ["ROC-AUC / PR-AUC", f"{test['roc_auc']:.3f} / {test['pr_auc']:.3f}"],
        ["Brier score", f"{test['brier']:.3f}"],
        ["Confusion matrix", f"TP {test['tp']}, FP {test['fp']}, FN {test['fn']}, TN {test['tn']}"],
    ]
    table(doc, ["Metric", "Value (threshold 0.424)"], rows, widths=[2.4, 4.0],
          caption="Table 6. Test-set performance of the isotonic-calibrated Random Forest.")
    para(doc,
         "The threshold 0.424 was selected on the validation split as the threshold maximising F1 "
         "(it also coincides with the >=95% recall operating point). On the untouched test set the "
         "model catches all 36 cancer patients (recall 100%), correctly clears 4 of 6 healthy "
         "patients (specificity 66.7%), and produces 2 false alarms (Figure 3). At threshold 0.5 "
         "the results are identical, which shows the model's separation is not sensitive to small "
         "threshold changes. ROC-AUC and PR-AUC are both 1.000 on this test set: the model ranks "
         "every cancer patient above every healthy patient, though with only 6 healthy patients "
         "this perfect ranking is fragile and must be read with the confidence intervals below.")
    figure(doc, ASSETS / "roc_pr.png", "Figure 3. ROC curve (AUC = 1.000) and precision-recall curve "
           "(AP = 1.000) on the test set.", width=4.0)
    figure(doc, ASSETS / "cm.png", "Figure 4. Confusion matrix on the test set at the validation-tuned "
           "threshold (0.42).", width=3.1)

    doc.add_heading("7.2 Uncertainty: bootstrap confidence intervals", level=2)
    boot = metrics["test_bootstrap_ci"]
    rows = [[name, f"[{boot[k]['low'] * 100:.1f}%, {boot[k]['high'] * 100:.1f}%]"]
            for k, name in [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
                            ("specificity", "Specificity"), ("f1", "F1"), ("roc_auc", "ROC-AUC")]]
    table(doc, ["Metric", "Bootstrap 95% CI"], rows, widths=[1.8, 2.4],
          caption="Table 7. Percentile bootstrap 95% confidence intervals (2,000 resamples of the 42 test patients).")
    para(doc,
         "With 42 test patients and only 6 healthy ones, one patient moves specificity by about 17 "
         "percentage points. The bootstrap interval for specificity (25.0%–100.0%) makes this "
         "uncertainty explicit; accuracy (88.1%–100.0%) and precision (86.8%–100.0%) are narrower "
         "because 36 of the 42 patients are positive. Reporting these intervals is more informative "
         "than presenting point estimates alone.")

    doc.add_heading("7.3 Calibration on the validation split", level=2)
    para(doc,
         "Calibration asks whether predicted probabilities match observed frequencies: among "
         "patients given ~70% risk, roughly 70% should be positive. Figure 5 compares the raw, "
         "sigmoid and isotonic curves; isotonic calibration was chosen by validation Brier score "
         "and the final test Brier score is 0.030, well below the dummy baseline's 0.143.")
    figure(doc, ASSETS / "calibration.png",
           "Figure 5. Calibration curves on the validation split (raw vs selected isotonic).", width=3.1)

    doc.add_heading("7.4 Medical-cost threshold analysis", level=2)
    para(doc,
         "Accuracy and F1 treat a false negative and a false positive as equally important, which "
         "is rarely true in screening. A simple cost model assigns weight 1 to a false alarm (FP) "
         "and weight k to a missed cancer (FN), and sweeps the threshold on the validation split to "
         "find the cheapest operating point for k in {1, 5, 10, 20}. This is an explicit analytical "
         "exercise; no clinical costs are claimed.")
    cost = metrics["cost_analysis"]
    rows = []
    for ratio, entry in cost.items():
        rows.append([
            ratio, f"{entry['optimal_threshold']:.2f}",
            f"{entry['cost_at_optimal']} (FN {entry['fn_at_optimal']}, FP {entry['fp_at_optimal']})",
            f"{entry['cost_at_selected']} (FN {entry['fn_at_selected']}, FP {entry['fp_at_selected']})",
        ])
    table(doc, ["FN:FP weight", "Best threshold", "Cost at best threshold",
                "Cost at current 0.42"], rows, widths=[1.0, 1.0, 2.2, 2.2],
          caption="Table 8. Validation-set cost analysis for different FN:FP weightings.")
    para(doc,
         "When an FN costs as much as 5 false alarms, the F1-tuned threshold (0.42) is already the "
         "cheapest choice. When a missed cancer is weighted 10× or 20× a false alarm, the optimal "
         "validation threshold drops to 0.16, which removes one extra missed cancer at the price "
         "of five false alarms on the 41-patient validation set. The application presents this "
         "table and the cost curves in the Performance → Balancing ablation tab; the production "
         "threshold stays at 0.42 because that is the value chosen by the validation protocol and "
         "changing it in the app's decision rule is left as a documented policy parameter.")
    figure(doc, ASSETS / "cost_curve.png",
           "Figure 6. Validation cost as a function of the decision threshold for four FN:FP weightings.",
           width=4.3)

    doc.add_heading("7.5 Explainability with SHAP", level=2)
    para(doc,
         "SHAP (SHapley Additive exPlanations) decomposes every prediction into per-feature "
         "contributions using the uncalibrated Random Forest (TreeExplainer). Global mean |SHAP| "
         "is dominated by SYMPTOM_COUNT (0.147), followed by CHRONIC_DISEASE (0.015), ALLERGY "
         "(0.011), ALCOHOL_CONSUMING (0.010) and AGE (0.006). This matches the EDA finding: the "
         "count of reported symptoms carries most of the signal. In the application, each result "
         "shows the top five contributing factors, their direction, and a compact diverging bar "
         "chart of push direction; a negative SHAP value means 'less risky than the dataset "
         "average', which is high because 86% of patients had cancer.")
    figure(doc, ASSETS / "shap_bar.png",
           "Figure 7. Global feature importance (mean absolute SHAP value).", width=4.2)

    doc.add_heading("7.6 Error analysis: when the model fails", level=2)
    ea = metrics["error_analysis"]
    rows = []
    for case in ea.get("test_cases", []):
        factors = ", ".join(s.replace("_", " ").title() for s in case["symptoms"])
        rows.append([
            case["error_type"], f"{case['age']} / {case['gender']}", case["symptom_count"],
            factors, case["true_label"], f"{case['probability'] * 100:.1f}%",
        ])
    table(doc, ["Type", "Age / Gender", "Symptoms", "Reported factors", "Truth", "Probability"],
          rows, widths=[1.1, 0.9, 0.7, 2.4, 0.7, 0.8],
          caption="Table 9. The two misclassified test patients (both false positives, threshold 0.42).")
    para(doc,
         "The model makes 2 errors on 42 test patients, and both are false positives: healthy "
         "patients aged 59 and 21 who each reported five symptoms. Because the survey label is "
         "almost a function of symptom count, a healthy patient with five symptoms lands exactly "
         "where the model expects cancer. These errors are the price of recall = 100% (zero "
         "missed cancers), and they are displayed in the application's 'When the model fails' "
         "screen together with the known blind spots: 0–1 symptoms never occur in training (the "
         "app shows a <5% floor for 0 symptoms and an amber 'outside training range' warning for "
         "1 symptom); the label mirrors symptom count; and with only 6 healthy test patients one "
         "false alarm moves specificity by ~17 points.")

    doc.add_heading("7.7 Comparison with baselines", level=2)
    para(doc,
         "The DummyClassifier (always 'cancer') scores 85.7% test accuracy but has zero "
         "specificity and ROC-AUC 0.5. The final model improves accuracy to 95.2%, specificity to "
         "66.7%, and F1 from 0.923 to 0.973. The symptom-count-only Random Forest already reaches "
         "CV ROC-AUC 0.946 (versus 0.956 for the final tuned model), which is stated openly: on "
         "this survey the questionnaire adds little beyond counting symptoms, and the project's "
         "value lies in the rigorous pipeline, not in a large accuracy gain.")

    # 8 Discussion
    doc.add_heading("8. Discussion and Limitations", level=1)
    for prefix, text in [
        ("Tiny test set. ", "42 patients, only 6 of them healthy. One patient moves specificity by "
         "~17 points. Bootstrap intervals are reported for selected held-out test metrics; repeated-CV standard deviations are descriptive fold variability, not confidence intervals."),
        ("Survey data, not clinical data. ", "answers are self-reported and the label is strongly "
         "coupled with symptom count. The model does not transfer to a real screening programme "
         "without external validation."),
        ("No patient identifiers. ", "deduplication relies on identical rows; near-duplicate "
         "patients may remain."),
        ("Binary label. ", "no stage, subtype or follow-up information, so severity or survival "
         "analysis is impossible."),
        ("Calibration and threshold are data-dependent. ", "isotonic calibration and the 0.42 "
         "threshold were fitted on 193 and 41 patients respectively; both would need to be "
         "re-estimated on a larger, ideally external, cohort."),
        ("Feature dominance. ", "SYMPTOM_COUNT carries most of the signal, so individual symptom "
         "SHAP values are small; the app explains this baseline effect instead of overselling the "
         "secondary factors."),
        ("Ethical and regulatory limits. ", "the demo is educational only; it carries a visible "
         "disclaimer and every generated PDF report repeats it."),
    ]:
        bullet(doc, text, bold_prefix=prefix)
    para(doc,
         "A methodological lesson from the project history: the original version reported 100% "
         "accuracy. That figure came from leakage (duplicates shared between training and test "
         "splits) combined with 100 fabricated synthetic patients. Rebuilding the pipeline with "
         "deduplication, split-before-preprocessing and no synthetic data produced lower but "
         "reproducible numbers, a dummy baseline for context, and a model that can be explained "
         "and audited.")

    # 9 Conclusion
    doc.add_heading("9. Conclusion and Future Work", level=1)
    para(doc,
         "For this dataset, an isotonic-calibrated Random Forest with a validation-tuned decision "
         "threshold is appropriate and defensible: it captures the symptom-count signal, avoids "
         "unnecessary resampling, reports held-out-test bootstrap intervals and descriptive CV fold variability, and makes its "
         "errors visible. The pipeline is reproducible from a single script (train_model.py), "
         "documented in a notebook, and exposed through a bilingual Streamlit demo that includes a "
         "colour-changing submit-gated gauge, per-factor push chart, saved PDF case report, WhatsApp "
         "sharing, persistent local case log with case comparison and aggregate statistics, and an "
         "error-analysis screen.")
    para(doc,
         "Future work: validate on an external cohort; collect richer features (imaging, laboratory "
         "results, longitudinal records); explore unequal-cost threshold policies in a prospective "
         "study; and add batch CSV scoring for research use. More complex models are not the "
         "bottleneck — better data and external validation are.")

    # App summary
    doc.add_heading("10. Interactive Application", level=1)
    para(doc,
         "The Streamlit app (app.py) loads the saved calibrated model and a raw Random Forest "
         "explainer. The sidebar collects patient name, gender, age and 13 Yes/No factor radios "
         "(including smoking). Results are hidden until the user presses Submit; pressing Submit "
         "computes the prediction, saves the answer to a local submissions/saved_cases.json file "
         "with a PDF copy, and reveals the result: the circular gauge changes colour with risk "
         "(red high, teal low, amber out-of-range, green '<5%' floor for zero symptoms) alongside a "
         "diverging SHAP push-direction bar chart. Changing any answer hides the result again until "
         "the next Submit. The one-page PDF case report (patient name and age, inputs, result, "
         "threshold, top 3 factors, date and disclaimer) can be downloaded or sent to WhatsApp (on "
         "mobile the PDF is attached via the share sheet; on PC it downloads and WhatsApp opens to "
         "attach the file). "
         "The case log tab lists saved cases (persisted across reloads in the local submissions "
         "folder), compares any two side by side, and "
         "displays aggregate statistics (mean risk, high/low counts, per-case bar chart, most "
         "frequent factors) with one-click demo cases. The performance tab has four sub-tabs "
         "(cross-validation including repeated 5×5, hold-out test with bootstrap CI and confusion "
         "matrix, balancing ablation with cost analysis, and diagnostics with ROC/PR, calibration "
         "and SHAP plots). A dedicated 'When the model fails' tab lists the test errors, validation "
         "error count and structural blind spots. The whole interface switches between English and "
         "Arabic (right-to-left layout) and uses mobile-friendly CSS.")

    doc.add_heading("References", level=1)
    for ref in [
        "1. Bhat, M. S. (n.d.). Lung Cancer [Dataset]. Kaggle. "
        "https://www.kaggle.com/datasets/mysarahmadbhat/lung-cancer",
        "2. Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.",
        "3. Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model "
        "Predictions. NeurIPS 30.",
        "4. Niculescu-Mizil, A., & Caruana, R. (2005). Predicting Good Probabilities with "
        "Supervised Learning. ICML.",
        "5. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. JMLR, 12, 2825–2830.",
        "6. Chawla, N. V., et al. (2002). SMOTE: Synthetic Minority Over-sampling Technique. "
        "JAIR, 16, 321–357.",
    ]:
        p = doc.add_paragraph(ref)
        p.paragraph_format.space_after = Pt(2)
        for run in p.runs:
            run.font.size = Pt(9.5)

    doc.add_heading("Appendix: Reproducibility", level=1)
    para(doc,
         "Environment: Python 3.13, scikit-learn 1.7.2, streamlit 1.51, shap 0.54.1, "
         "imbalanced-learn 0.14.2, pandas 2.3.3, numpy 2.3.5. Commands: "
         "py -3.13 -m pip install -r requirements.txt; py -3.13 train_model.py (regenerates all "
         "artifacts in assets/); py -3.13 -m streamlit run app.py (starts the demo). "
         "All random seeds are fixed at 42.")
    para(doc, "Artifacts: assets/metrics.json (all metrics), model.pkl (isotonic-calibrated RF), "
              "raw_model.pkl (uncalibrated RF for SHAP), feature_names.pkl, symptom_cols.pkl, "
              "calibration/cm/roc_pr/model_comparison/eda_*/cost_curve/shap_* PNG figures; "
              "lung_cancer_analysis.ipynb (notebook walkthrough).")

    path = OUT / "Lung_Cancer_Project_Report.docx"
    doc.save(path)
    print("saved", path)


# -------------------------------------------------------------- Q&A SHEET ----
def build_qa():
    doc = Document()
    style_doc(doc)
    para(doc, "Defence Q&A Sheet", bold=True, size=22, color=RED,
         align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4)
    para(doc, "Lung Cancer Risk Prediction from Patient Surveys — likely questions and concise answers",
         italic=True, size=10.5, color=GREY, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=14)

    qa = [
        ("What problem does your project solve?",
         "It estimates the probability that a patient has lung cancer from a 15-item survey "
         "(gender, age and 13 binary risk factors/symptoms), and turns that probability into a "
         "risk flag at a threshold tuned on a validation split."),
        ("Why did you choose lung cancer?",
         "It is a classification problem with real medical relevance, a public trusted dataset, and "
         "a strong imbalance that makes methodology (leakage, recall, threshold) matter more than raw accuracy."),
        ("What is the dataset and where did you get it?",
         "Kaggle 'Lung Cancer' survey (mysarahmadbhat/lung-cancer), a public trusted repository: "
         "309 rows × 16 columns. After removing 33 exact duplicates, 276 unique patients remain "
         "(238 cancer / 38 healthy)."),
        ("Why did you remove duplicates?",
         "Duplicates put identical patients in both training and test sets, which inflates scores. "
         "Removing them is the first leakage-control step; 276 patients stay."),
        ("How did you split the data and why three sets?",
         "Stratified 70/15/15 split with seed 42: 193 train, 41 validation, 42 test. Training fits "
         "the models; validation chooses calibration and the decision threshold and runs cost "
         "analysis; test is used once for the final evaluation."),
        ("What is data leakage and how did you prevent it?",
         "Leakage is when test information influences training. Prevention: deduplicate first; "
         "split before preprocessing; fit scaling, SMOTE, calibration and threshold only on "
         "training or validation folds; never tune on test; no synthetic patients in the final dataset."),
        ("Which algorithms did you compare?",
         "10-fold stratified CV on the development set (train + validation; 234 patients) comparing "
         "Logistic Regression (linear baseline), K-Nearest Neighbours, Random Forest, Gradient "
         "Boosting and a DummyClassifier, scored on accuracy, precision, "
         "recall, F1, balanced accuracy and ROC-AUC (Table 3 in the report)."),
        ("Why Random Forest?",
         "It gives top AUC/F1 (CV AUC 0.953, F1 0.937 in the raw comparison; development CV AUC 0.956, "
         "F1 0.959), handles non-linear feature interactions, and supports SHAP explanations."),
        ("Which hyper-parameters did you tune and how?",
         "GridSearchCV on the training split only (5-fold stratified CV, ROC-AUC): n_estimators "
         "{200,400}, max_depth {None,3,4,6}, min_samples_leaf {1,2,4}, max_features {sqrt,0.7}. "
         "Best: 200 trees, max_depth 3, min_samples_leaf 1, max_features 0.7."),
        ("How did you handle class imbalance?",
         "With an ablation, not an assumption: plain training, class_weight='balanced' and SMOTE "
         "(inside each fold) were compared with 10-fold CV on the development set. Plain training won "
         "on F1 (0.959 vs "
         "0.937 and 0.906), so no resampling is used; imbalance is handled by the decision threshold."),
        ("What is the decision threshold and why 0.42?",
         "It is the probability cut-off converting a probability into cancer/no-cancer. It is "
         "tuned on validation only: 0.424 maximises F1 (and is the >=95% recall point), never "
         "tuned on test. There is no slider in the app; the threshold is fixed for consistency."),
        ("What are your main test results?",
         "At threshold 0.42 on 42 untouched test patients: accuracy 95.2%, precision 94.7%, "
         "recall 100% (0 missed cancers), specificity 66.7% (4/6 healthy cleared), F1 97.3%, "
         "ROC-AUC 1.000, PR-AUC 1.000, Brier 0.030; confusion matrix 36 TP, 2 FP, 0 FN, 4 TN."),
        ("Is a ROC-AUC of 1.000 realistic?",
         "On this test set it means every cancer patient scored above every healthy patient. With "
         "only 6 healthy test patients that is fragile: bootstrap specificity CI is 25%–100%, and "
         "repeated 5×5 CV gives AUC 0.943 ± 0.037 (fold variability only). It is reported with that caveat, not "
         "as proof of clinical perfection."),
        ("What is calibration and what did you find?",
         "Calibration checks whether predicted probabilities match observed frequencies. "
         "Validation Brier: raw 0.0333, sigmoid 0.0328, isotonic 0.0323. Isotonic was selected "
         "(fitted on train with inner 5-fold CV); test Brier is 0.030."),
        ("Why is accuracy not your headline metric?",
         "Because 86% of patients have cancer, so always predicting 'cancer' gives 85.7% test / "
         "86.3% mean development-CV accuracy with zero specificity. Accuracy alone is not sufficient here; recall, "
         "precision, F1, specificity, AUC and the confusion matrix are reported."),
        ("What did you learn from the EDA?",
         "The label is almost a function of symptom count: no patient has 0–1 symptoms, and a "
         "symptom-count-only forest reaches CV AUC 0.946. Also 33 duplicate rows existed, so "
         "deduplication is essential. This is stated openly in notebook §3 and §7 and in the app."),
        ("How do you explain individual predictions?",
         "SHAP (TreeExplainer on the raw RF). The app shows the top-5 factors with direction "
         "(positive/negative), values, and a diverging push bar chart. SYMPTOM_COUNT dominates "
         "(mean |SHAP| 0.147), followed by CHRONIC_DISEASE, ALLERGY, ALCOHOL_CONSUMING and AGE."),
        ("Why use the raw RF for SHAP instead of the calibrated model?",
         "TreeExplainer needs the tree ensemble; CalibratedClassifierCV wraps it. The calibrated "
         "model is used for the probability/decision; SHAP comes from the underlying uncalibrated "
         "Random Forest (raw_model.pkl). It explains raw forest output, not additive contributions "
         "to the calibrated probability displayed by the app."),
        ("What are your model's mistakes?",
         "Two test false positives (healthy patients aged 59 and 21, each reporting 5 symptoms; "
         "probabilities 0.561 and 0.737) and zero false negatives. The app has a 'When the model "
         "fails' screen listing them and the known blind spots."),
        ("What happens if a patient reports 0 or 1 symptoms?",
         "The survey only contains 2–12 symptoms, so the model has never seen these cases. The "
         "app shows a green '<5%' low-risk floor for 0 symptoms and an amber 'outside training "
         "range' warning with the raw score for 1 symptom; both carry a caveat instead of pretending "
         "the score is reliable."),
        ("What is your repeated 5×5 CV result?",
         "RepeatedStratifiedKFold (5 folds × 5 repeats = 25 fits) with isotonic calibration inside: "
         "ROC-AUC 0.943 ± 0.037, F1 0.957 ± 0.015, recall 0.964 ± 0.027, balanced accuracy "
         "0.823 ± 0.074. These are mean ± standard deviation across folds, not confidence intervals."),
        ("What is the cost-based threshold analysis?",
         "Cost = k × FN + 1 × FP on validation, for k = 1, 5, 10, 20. At k = 1 and 5 the current "
         "0.42 threshold is cheapest. At k = 10–20 the optimal validation threshold drops to 0.16 "
         "(cost 5 vs 20/40) removing the two missed validation cancers at the price of five false "
         "alarms. It is an assumption-driven exercise, shown in the app and report."),
        ("What are the limitations of the project?",
         "Tiny test set (42, only 6 healthy); survey data not clinical data; label tied to symptom "
         "count; no patient IDs so near-duplicates may remain; binary target; calibration and "
         "threshold fitted on small samples; educational only — not a medical device."),
        ("Why does the app have a PDF report and WhatsApp button?",
         "To make results usable and auditable: after pressing Submit the PDF contains the "
         "patient's name and age, inputs, result, threshold, top 3 SHAP factors, date and the "
         "disclaimer; the WhatsApp button sends that PDF file on mobile (Web Share API) or "
         "downloads it and opens WhatsApp on desktop to attach it (fully automatic attachment "
         "would need the WhatsApp Business API)."),
        ("What is stored in the case log?",
         "Each submitted answer is saved locally in submissions/saved_cases.json with a PDF copy in "
         "the same folder on the machine running the app; nothing is sent to a server. "
         "The log supports comparison of two cases, aggregate statistics and a one-click demo of "
         "four sample patients (demo cases stay in the session only)."),
        ("How do I run the project?",
         "py -3.13 -m pip install -r requirements.txt; py -3.13 train_model.py to regenerate "
         "assets; py -3.13 -m streamlit run app.py to launch the demo; open "
         "lung_cancer_analysis.ipynb for the seven-section notebook walkthrough."),
        ("What would you do with more time or data?",
         "External validation on a larger clinical cohort; richer features (imaging, labs, "
         "longitudinal data); a prospective study of threshold policy; batch CSV scoring; keep "
         "the same leakage-free evaluation protocol."),
    ]
    for idx, (q, a) in enumerate(qa, 1):
        p = doc.add_paragraph()
        r1 = p.add_run(f"Q{idx}. {q}")
        r1.bold = True
        r1.font.color.rgb = DARK
        r1.font.size = Pt(10.5)
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(1)
        ans = doc.add_paragraph()
        r2 = ans.add_run(a)
        r2.font.size = Pt(10)
        ans.paragraph_format.left_indent = Inches(0.25)
        ans.paragraph_format.space_after = Pt(2)

    doc.add_heading("Numbers to remember", level=1)
    table(doc, ["Item", "Value"], [
        ["Raw / clean rows", "309 → 276 (238 cancer / 38 healthy)"],
        ["Split", "193 train / 41 validation / 42 test"],
        ["Best params", "200 trees, depth 3, leaf 1, max_features 0.7"],
        ["10-fold CV (development set)", "AUC 0.956, F1 0.959, recall 0.969"],
        ["Repeated 5×5 CV", "AUC 0.943 ± 0.037, F1 0.957 ± 0.015 (fold variability, not CI)"],
        ["Calibration", "isotonic (Brier 0.0323 vs raw 0.0333)"],
        ["Threshold", "0.424 (validation best-F1 = recall>=95%)"],
        ["Test", "acc 95.2%, prec 94.7%, recall 100%, spec 66.7%, F1 97.3%, AUC 1.000, Brier 0.030"],
        ["Bootstrap 95% CI", "accuracy 88.1–100%, specificity 25–100%"],
        ["Errors on test", "2 false positives (5 symptoms each), 0 false negatives"],
        ["Count-only baseline", "CV AUC 0.946"],
        ["Dummy baseline", "accuracy 85.7%, AUC 0.5"],
    ], widths=[2.0, 4.2], font_size=9)

    path = OUT / "Defense_QA_Sheet.docx"
    doc.save(path)
    print("saved", path)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    build_report()
    build_qa()
