# Phase 1–2 release-candidate review

## Scope and safety boundary

This is a local release candidate prepared from the supplied Phase 1–2 export. No Git commit, push, merge, or remote repository modification has been performed. The original export ZIP was preserved. This candidate intentionally excludes the `.git` directory because the supplied Git copy was shallow and must not be mistaken for complete contributor history.

## Attribution

- **Mohammed Adel** — original Data Preprocessing & Cleaning and Machine Learning Model Development; subsequent Phase 1–2 security, privacy, leakage-prevention, evaluation and automated-testing improvements.
- **Reda Karam** — remaining original project tasks and contributions.

This attribution reflects the team's clarification and does not rewrite the original Git history.

## Corrections included in this candidate

1. Replaced the naive repeated-CV confidence interval formula with descriptive mean and sample standard deviation only. Repeated/overlapping folds are dependent; no conventional 95% CI is claimed for them.
2. Clarified the scope of nested CV: it estimates a tuned Random Forest procedure, not every upstream model-selection decision in the full workflow.
3. Clarified SHAP scope: SHAP explains the uncalibrated Random Forest output; it is not presented as an additive explanation of the calibrated probability.
4. Strengthened persisted-case validation for timestamp format, IDs, age, gender, binary feature ranges, symptom-count consistency, probabilities, explanation fields, and PDF basename safety.
5. Persisted PDF copies are anonymized unless `LUNG_APP_STORE_NAMES=1` is explicitly enabled. Downloadable session PDFs may still contain the entered name.
6. Synchronized app metrics, README, notebook narrative, report generator, Q&A sheet, and generated report artifacts with development-only CV metrics.
7. Added/updated tests for descriptive CV variability and strict saved-case validation.
8. Preserved original model pickle files and non-metric asset images. `assets/metrics.json` was updated to remove stale all-rows CV values.

## Verification status

### Initial static review environment

- ZIP integrity: passed.
- Python compilation (`train_model.py`, `security_utils.py`, `app.py`, `report/build_report.py`): passed.
- That initial review container used scikit-learn 1.8.0 while the serialized model artifacts were created with 1.7.2, so version warnings were observed there. This mismatch was resolved for the owner's final local verification by using the pinned Python 3.13 environment and scikit-learn 1.7.2.

### Final owner-run verification (Windows, Python 3.13.6)

- Runtime and development dependencies installed successfully.
- Automated tests: **33 collected, 32 passed, 1 skipped, 0 failed**.
- The skipped test is the symlink-escape check because symlinks were unavailable in the tested environment. The Streamlit end-to-end security test passed.
- The project owner confirmed a manual Streamlit smoke test in Arabic and English, including prediction, SHAP, evaluation/diagnostic views, dataset/EDA, case-log operations and PDF generation/download.
- The complete training pipeline was not re-run; existing trained model artifacts were preserved. No model retraining was part of the final documentation/package synchronization.

## Remaining pre-publication checks

1. Verify complete contributor history against the live GitHub repository before any publication. The provided repository copy is shallow.
2. Review the actual Git working-tree diff and confirm no secrets, identifiable patient data, local submissions, or generated cache files are staged.
3. Obtain explicit owner approval before any commit or push.
4. Treat the dataset as a small public survey, not clinical evidence. The project is educational only and is not a diagnostic or screening tool.

## GitHub safety

No commit, push, merge, branch update, release, or remote setting change has been performed. This ZIP is a local candidate for user review only.
