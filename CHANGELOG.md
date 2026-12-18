# Changelog

## Original project (unchanged)
Commits `bac5165` … `eb64a1e` on `main` (7 commits, 2026-12-15): dataset, training pipeline, notebook, Streamlit app, report, Q&A sheet and video script. Team member names are not recorded in the repository.

## Improvements on branch `improvements/phase-1-2` (base `eb64a1e`, uncommitted)

### Phase 1: Privacy, security, documentation
- **New `security_utils.py`:** `clean_name`, `esc`, `js_string`, `safe_pdf_filename`, `resolve_inside`, `delete_stored_file`, `storage_config`, `sanitize_for_storage`, `validate_saved_cases`.
- **`app.py` input handling:** patient name limited to 60 characters (`max_chars`) and stripped of control/bidi characters.
- **HTML escaping:** the patient name is escaped where it is rendered with `unsafe_allow_html` (submitted banner, case comparison card). Values placed in the WhatsApp inline `<script>` use `js_string`, so `</script>` cannot break out.
- **Path safety:** stored PDF names are `<timestamp>_<hash>.pdf` and resolved inside `submissions/`; deletion refuses anything outside it; saved-case JSON is validated on load and unsafe `pdf_file` references are dropped; JSON writes are atomic.
- **Privacy by default:** nothing is written to disk unless enabled with `LUNG_APP_PERSIST_CASES`, `LUNG_APP_SAVE_PDFS`, `LUNG_APP_STORE_NAMES`. Names are blanked in persisted JSON unless opted in. UI text updated to match (`session_note`, `saved_note`, `log_title`, `log_caption`).
- **`.gitignore`:** secrets, virtualenvs, generated and local-only files, `submissions/`.
- **`README.md`:** provenance section separating original work from these improvements, storage settings, corrected-CV table, how to run tests. Two statements about auto-saving were corrected.

### Phase 2: ML evaluation and testing
- **Leakage fix (`train_model.py`, notebook):** model comparison, symptom-count baseline, balancing ablation and repeated 5x5 CV previously ran on all rows, including the test split, and the balancing strategy was chosen from them. They now use the development set (train + validation) only.
- **Additions:** `make_splits`, `assert_disjoint_splits`, `nested_cv_auc` (results stored as `nested_cv_dev`), SMOTE-safe calibration (SMOTE runs inside each calibration fold), `--out-dir` option.
- **Deployed artifacts preserved:** same strategy, parameters, calibration, threshold (0.424) and held-out test metrics are retained from the supplied artifacts. Model pickle files and diagnostic images are preserved. The metrics JSON is synchronized in the release-candidate follow-up below.
- **Notebook:** evaluation cells and narrative patched. The output for the changed repeated-CV cell was cleared to prevent stale statistics from being displayed; re-run that cell in Jupyter to refresh it.
- **Tests (33 collected, in `tests/`):** preprocessing and splits, evaluation procedures, deployed-artifact reproduction, static guard against test-set use before final evaluation, security helpers, and an end-to-end app test with a hostile patient name. In the owner-tested Windows/Python 3.13.6 environment, 32 passed and one symlink-specific test was skipped because symlinks were unavailable; the end-to-end app test passed.
- **`requirements-dev.txt`:** pytest, nbconvert, ipykernel.

### Release-candidate follow-up corrections
- Replaced the naive repeated-CV `mean ± 1.96 × SD / sqrt(n)` interval with mean and standard deviation only; overlapping CV folds are not treated as independent observations.
- Synchronized `assets/metrics.json` with the corrected development-only evaluation metrics while preserving trained model binaries and plots.
- Updated app, notebook, report generator, README, and Q&A language to distinguish repeated-CV fold variability from held-out-test bootstrap intervals.
- Clarified that SHAP values explain the underlying uncalibrated Random Forest output, not additive contributions to calibrated probabilities.
- Strengthened persisted-case schema validation and anonymized persisted PDF copies unless `LUNG_APP_STORE_NAMES=1` is explicitly enabled.
- Regenerated report DOCX/PDF artifacts from the corrected metrics; corrected the cover-page team attribution and explicitly documented the original task split.
- Corrected the report's 10-fold CV description and table caption to say development set (train + validation; 234 patients), not the full cleaned dataset.
- Corrected the Streamlit CV captions in English and Arabic, and the stale notebook section 5 narrative.
- Updated README release status and regeneration instructions to reflect the synchronized documentation.


## Contributor attribution

- **Mohammed Adel** — original Data Preprocessing & Cleaning and Machine Learning Model Development; subsequent Phase 1–2 security, privacy, leakage-prevention, evaluation and automated-testing improvements.
- **Reda Karam** — remaining original project tasks and contributions.

See `CONTRIBUTORS.md` for the full attribution note.


### Final local verification (2026-12-19)
- Owner confirmed installation of runtime and development dependencies in Python 3.13.6.
- Automated tests: 32 passed, 1 symlink-specific skip, 0 failed.
- Owner confirmed the manual Streamlit smoke test in Arabic and English, including prediction, SHAP, evaluation/diagnostic views, case log and PDF flow.
- No model retraining, Git commit, or Git push was performed during final documentation packaging.
