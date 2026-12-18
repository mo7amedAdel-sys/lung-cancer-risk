# GitHub release notes — Phase 1 & 2 improvements

This release candidate adds security/privacy hardening and improves the machine-learning evaluation workflow while preserving the original team project and contributor attribution.

## Original contributors

- Mohammed Adel — Data Preprocessing & Cleaning; Machine Learning Model Development.
- Reda Karam — remaining original project tasks and contributions.

## Subsequent improvements in this fork

- Input sanitization, HTML/JavaScript escaping, path traversal protection, safe file deletion, atomic JSON writes, and strict validation of persisted case records.
- Privacy-by-default local storage; persisted PDFs are anonymized unless name retention is explicitly enabled.
- Development-only model comparison and threshold selection; held-out test data is reserved for final evaluation.
- SMOTE remains inside training folds; split-overlap assertions and automated tests are included.
- Repeated-CV reporting now uses mean and fold standard deviation only, not an invalid confidence interval based on dependent folds.
- Clear distinction between SHAP explanations of raw Random Forest output and calibrated probabilities.
- Updated README, changelog, contributors, notebook narrative, test notes, and regenerated project/Q&A reports.

## Validation status

- Owner-tested on Windows with Python 3.13.6, Streamlit 1.51.0, scikit-learn 1.7.2 and pytest 9.2.0.
- Automated suite: 33 collected, 32 passed, 1 skipped, 0 failed. The skipped test checks symlink escape and was skipped because symlinks were unavailable in the tested environment; the Streamlit end-to-end security test passed.
- The project owner also confirmed a manual application smoke test in Arabic and English, including prediction, SHAP, evaluation views, case-log operations and PDF generation/download.
- Repository-history verification, final Git diff approval, and any commit/push remain the repository owner's responsibility.

## Important limitation

This is an educational classifier trained on a small public survey dataset. It is not a validated medical device, screening recommendation, or diagnostic tool.
