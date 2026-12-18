# Submission guide

## Included in this package

- `app.py`, `security_utils.py`, and `train_model.py` — application, security/privacy helpers, and training/evaluation pipeline.
- `survey_lung_cancer.csv` — the public survey dataset used by the project.
- `assets/` — deployed model artifacts, metrics, feature metadata, and figures required by the app.
- `lung_cancer_analysis.ipynb` — the analysis and methodology walkthrough.
- `report/Lung_Cancer_Project_Report.pdf` and `.docx` — final project report.
- `report/Defense_QA_Sheet.pdf` and `.docx` — oral-defence preparation sheet.
- `tests/` — automated preprocessing, evaluation, and security tests.
- `README.md`, `CONTRIBUTORS.md`, `CHANGELOG.md`, `REVIEW_NOTES.md`, and validation/release notes.

## Run locally (Python 3.13 recommended)

```bash
py -3.13 -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pytest tests -v
streamlit run app.py
```

On macOS/Linux, activate the environment with `source .venv/bin/activate`.

## Team attribution

The original team contributions are documented in `CONTRIBUTORS.md`: Mohammed Adel — Data Preprocessing & Cleaning and Machine Learning Model Development; Reda Karam — remaining original project tasks. Later security, privacy, evaluation and automated-test improvements in this fork are listed separately.

## Important limitation

This is an educational machine-learning project based on a small public survey dataset. It is not clinically validated, is not a medical device or screening recommendation, and must not be used to diagnose or make medical decisions. Do not enter identifiable real-patient information into the demo.
