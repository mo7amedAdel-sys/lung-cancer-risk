# Lung Cancer Risk Prediction from Patient Surveys

Supervised binary classification project (ML course assignment) with a leakage-free pipeline, honest evaluation, and an interactive Streamlit demo.

## Provenance: original work vs. later improvements

**Original project (unchanged history).** Commits `bac5165` … `eb64a1e` on `main` (7 commits, all dated 2026-12-15) contain the dataset, the training pipeline, the notebook, the Streamlit app, the report, the Q&A sheet and the video script. Everything described in the rest of this README comes from that work unless it is marked below. Contributor attribution is documented in [`CONTRIBUTORS.md`](CONTRIBUTORS.md): Mohammed Adel contributed Data Preprocessing & Cleaning and Machine Learning Model Development; Reda Karam handled the remaining original project tasks.

**Subsequent improvements (this fork, branch `improvements/phase-1-2`).** Added on top of the original history; no original commit was rewritten.

| Area | Change | Files |
|---|---|---|
| Privacy | Nothing is written to disk by default. Saving cases / PDFs / names is opt-in (see below). Saved PDF names no longer contain the patient name. | `app.py`, `security_utils.py` |
| Security | Patient name is length-limited and stripped of control/bidi characters; all user-controlled text rendered as HTML is escaped; values embedded in the WhatsApp `<script>` are escaped; stored file names are validated so they cannot leave `submissions/`; saved-case JSON is validated on load. | `app.py`, `security_utils.py` |
| ML evaluation | Model comparison, symptom-count baseline, balancing ablation and repeated CV now use only the development set (train + validation). Previously they ran on all rows, so the test split influenced the choice of balancing strategy. Added nested CV, a split-overlap check, SMOTE-safe calibration, and `--out-dir`. | `train_model.py`, notebook |
| Tests | 33 automated tests (preprocessing, splits, evaluation, deployed-artifact checks, security, an end-to-end app test with a hostile name). | `tests/` |
| Repo hygiene | `.gitignore` covers secrets, virtualenvs and generated files; `requirements-dev.txt`. | `.gitignore` |

### Storage settings (privacy by default)

| Environment variable | Default | Effect when set to `1` |
|---|---|---|
| `LUNG_APP_PERSIST_CASES` | off | write submitted cases to `submissions/saved_cases.json` |
| `LUNG_APP_SAVE_PDFS` | off | save a PDF copy in `submissions/`; the persisted PDF is anonymized unless name storage is explicitly enabled |
| `LUNG_APP_STORE_NAMES` | off | opt in to retaining patient names in persisted JSON and persisted PDF copies (otherwise names are blanked/anonymized) |

### Deployed model: unchanged

The leakage fix changes which rows are used for model comparison and development-time evaluation: the held-out test split is reserved for final evaluation. The selected strategy (`none`), tuned parameters, isotonic calibration and validation threshold (0.424) are retained from the supplied Phase 1–2 artifacts. The trained model pickle files and existing diagnostic images are preserved in this release candidate. `assets/metrics.json` was updated to match the corrected development-only metrics in `docs/metrics_dev_only_cv.json`; it is the one file under `assets/` intentionally changed so the app no longer displays stale CV figures. The complete training pipeline was not re-run in this review environment.

| CV metric (tuned RF, no resampling) | Original (all rows) | Corrected (train+validation only) |
|---|---|---|
| 10-fold ROC-AUC (development set) | — | 0.956 |
| 10-fold F1 (development set) | — | 0.959 |
| Repeated 5×5 ROC-AUC (mean ± fold SD) | — | 0.943 ± 0.037 |
| Repeated 5×5 F1 (mean ± fold SD) | — | 0.957 ± 0.015 |
| Nested tuned-RF ROC-AUC (mean ± outer-fold SD) | — | 0.954 ± 0.049 |

The report PDFs/DOCX files, Q&A sheet, notebook narrative, and app captions have now been synchronized with the corrected development-only CV metrics. The 10-fold comparison, balancing ablation, symptom-count baseline and repeated 5×5 CV use the 234-patient development set (193 train + 41 validation); the 42-patient test set is reported separately. The validation split is used for calibration and threshold choices, so it is not an untouched hold-out for those decisions.

### Run the tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest tests -q
python train_model.py --out-dir /tmp/candidate   # re-train without touching assets/
```

## Results at a glance

Isotonic-calibrated Random Forest, evaluated **once** on a held-out test set of 42 patients, at the decision threshold tuned on a separate validation split (0.42):

| Metric | Value |
|---|---|
| Accuracy | 95.2% |
| Precision | 94.7% |
| Recall (sensitivity) | **100%** (0 missed cancers) |
| Specificity | 66.7% (4 of 6 healthy cleared) |
| F1-score | 97.3% |
| ROC-AUC | 1.000 |
| PR-AUC | 1.000 |
| Brier score (calibration) | 0.030 |

Development-set cross-validation: the tuned Random Forest (no resampling) has 10-fold ROC-AUC 0.956 and F1 0.959. Repeated 5×5 CV gives ROC-AUC 0.943 ± 0.037 and F1 0.957 ± 0.015 (mean ± fold standard deviation, not a confidence interval). See `docs/metrics_dev_only_cv.json` for all candidate metrics and `REVIEW_NOTES.md` for interpretation caveats.
Bootstrap 95% CI on the test set: accuracy 0.881–1.000, specificity 0.250–1.000 (small test set, wide uncertainty reported openly).
Medical-cost analysis (validation): at FN:FP weights 1:1–5:1 the 0.42 threshold is already cheapest; at 10:1–20:1 the optimal validation threshold drops to 0.16 (cost 5 vs 20/40).
Dummy baseline ("always predict cancer"): 85.7% accuracy — which is why accuracy alone is not used as the headline metric.

## What makes this project stand out

- **Leakage controls** — exact duplicates removed (309 → 276 rows); train/validation/test splits are disjoint; data-dependent fitting, calibration and resampling are confined to their designated training/CV folds.
- **No fabricated data** — the original version of this project invented 100 synthetic patients; that step was removed.
- **Imbalance handled at decision time** — an ablation shows resampling hurts F1 here; a threshold tuned on validation fixes recall instead.
- **A dummy baseline and a count-only baseline** — the symptom count alone reaches AUC ≈0.96, and the project says so instead of hiding it.
- **Calibrated probabilities and SHAP explanations** — isotonic calibration (selected by validation Brier score) is used for displayed probabilities. SHAP values explain the underlying uncalibrated Random Forest output, not additive contributions to the calibrated probability. Repeated-CV fold variability and held-out-test bootstrap intervals are reported separately.
- **Honest error analysis and cost analysis** — the 2 test errors (both false positives) are listed in a dedicated "When the model fails" screen, and a validation-only cost curve shows how the threshold moves when a missed cancer costs 1–20× a false alarm.
- **A demo built for communication** — submit-gated colour-changing circular gauge, per-factor push chart, Arabic/English UI, downloadable one-page PDF case report, optional local PDF persistence, WhatsApp PDF share, and an optional persistent case log with two-case comparison and aggregate statistics.

## Interactive demo features

- Interactive demo features

- Submit-gated prediction: the patient enters their name and age (gender, age, and 13 Yes/No factor radios including smoking); the result, gauge and PDF stay hidden until **Submit** is pressed. Changing any answer hides the result again until the next Submit. 0 symptoms shows a `<5%` low-risk floor (the survey has no 0–1 symptom patients); 1 symptom shows an amber "outside training range" warning.
- Submit & PDF: pressing **Submit** computes the result (kept in the browser session only; saving to `submissions/` is opt-in, see *Storage settings*), and shows the one-page PDF report (patient name/age, inputs, result, threshold, top 3 SHAP factors, date, disclaimer) with a download button and a **Send PDF on WhatsApp** button — on mobile it attaches the PDF via the share sheet; on PC the PDF downloads and WhatsApp opens to attach it manually.
- Case log & stats: submitted cases are kept for the session (and persist across reloads only if storage is enabled), compare any two side by side, load 4 demo cases (session-only), view aggregate risk and most frequent factors.
- Performance tab: cross-validation (incl. repeated 5×5), hold-out test (bootstrap CI, confusion matrix), balancing ablation (incl. cost analysis), diagnostics (ROC/PR, calibration, SHAP).
- "When the model fails" tab: test errors, validation error count, known blind spots.
- Report and Q&A: `report/Lung_Cancer_Project_Report.docx/.pdf` (10 pages) and `report/Defense_QA_Sheet.docx/.pdf` (3 pages).

- **Honest limitations** — 6 healthy patients in the test set means specificity is noisy; the model is screening-support, not diagnosis.

## Files

| File | Purpose |
|---|---|
| `lung_cancer_analysis.ipynb` | Notebook following the 7 required rubric sections, with stored outputs |
| `train_model.py` | Reusable pipeline: cleaning, CV, tuning, ablation, calibration, SHAP; writes `assets/` |
| `app.py` | Streamlit demo: submit-gated patient form, circular risk gauge, SHAP factors, saved PDF report, case log & stats, error-analysis tab, AR/EN |
| `report/` | `Lung_Cancer_Project_Report.docx/.pdf` (10 pages), `Defense_QA_Sheet.docx/.pdf` (3 pages), `build_report.py` (regenerates both from `docs/metrics_dev_only_cv.json`) |
| `docs/video_script_60s.md` | 60-second demo narration and shot list for the submission video |
| `survey_lung_cancer.csv` | Dataset (Kaggle *Lung Cancer* survey, 309 rows) |
| `assets/` | Trained model, metrics, and figures consumed by the app |

## Setup and run (Windows, Python 3.13)

```bash
py -3.13 -m pip install -r requirements.txt

# 1) reproduce training + all figures (writes assets/)
py -3.13 train_model.py

# 2) open the notebook with the 7-section walkthrough
py -3.13 -m jupyter notebook lung_cancer_analysis.ipynb

# 3) launch the interactive demo
py -3.13 -m streamlit run app.py
```

## Deploy (Streamlit Community Cloud, free, no credit card)

1. Push this repo to GitHub (public).
2. Go to <https://share.streamlit.io> and sign in with GitHub.
3. Click **Create app** → **Deploy a public app from GitHub**.
4. Repository: `mo7amedAdel-sys/lung-cancer-risk`, Branch: `main` (after the owner reviews and publishes the approved changes), Main file path: `app.py`.
5. Click **Deploy**. The first build takes 2–4 minutes; you get a public `*.streamlit.app` link.

`assets/` (models, metrics, figures) is committed, so training does not run on the server.

Local submissions are written to `submissions/` (git-ignored): `saved_cases.json` holds submitted answers when persistence is enabled. Enabling `LUNG_APP_SAVE_PDFS=1` stores report PDFs that include patient-provided information; this is a separate opt-in and must be enabled only with appropriate consent and access controls. `LUNG_APP_STORE_NAMES=1` is the explicit opt-in for retaining names in persisted JSON and persisted PDFs. Downloaded PDFs shown to the user can contain the entered name; the separately persisted PDF copy is anonymized by default. On Streamlit Community Cloud the filesystem is ephemeral, so local saves persist only while the app instance is alive.

## Rubric mapping

| Required section | Where |
|---|---|
| 1. Introduction and problem definition | Notebook §1 |
| 2. Dataset collection (trusted source) | Notebook §2 — Kaggle `mysarahmadbhat/lung-cancer` |
| 3. Data preprocessing | Notebook §3 (incl. EDA and the symptom-count finding) |
| 4. Splitting the dataset | Notebook §4 — stratified 70/15/15 |
| 5. Model building and training | Notebook §5 — 4 models + dummy, grid search, balancing ablation, calibration |
| 6. Model evaluation | Notebook §6 — accuracy, precision, recall, F1, confusion matrix, ROC/AUC, PR, calibration, SHAP |
| Discussion and limitations | Notebook §7 (bonus) |

## Medical and privacy limitations

This is an educational survey-classification demonstration, not a validated clinical tool, screening recommendation, or diagnosis. The dataset is small, class-imbalanced, and symptom-count is strongly associated with the target label; unusually high test metrics must not be interpreted as evidence of real-world clinical performance. Do not enter identifiable patient information unless you have a lawful basis, appropriate consent, and suitable deployment safeguards. Persisted PDFs are anonymized by default. Setting `LUNG_APP_STORE_NAMES=1` explicitly opts in to retaining names in both saved JSON records and persisted PDFs. Downloaded reports may still display the name entered for that session.

## Dataset note

Source: <https://www.kaggle.com/datasets/mysarahmadbhat/lung-cancer> — a public survey dataset with 309 rows × 16 columns. After removing 33 exact duplicates, 276 unique patients remain (238 cancer / 38 healthy). In this dataset the label is strongly coupled with the number of reported symptoms, so results should be read as a methodological demonstration, not as clinical evidence.
