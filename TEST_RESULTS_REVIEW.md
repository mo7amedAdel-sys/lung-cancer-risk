# Test results — final local release candidate

## Automated tests

**Environment used by the project owner:** Windows (`win32`), Python **3.13.6**, pytest **9.2.0**, Streamlit **1.51.0**, scikit-learn **1.7.2**.

Command:

```bash
python -m pytest tests -v
```

Result: **33 collected — 32 passed, 1 skipped, 0 failed** (27.80 seconds).

The skipped test is `test_resolve_inside_accepts_plain_name_and_rejects_symlink_escape`; the test reports `symlinks unavailable` on the tested Windows environment. The Streamlit end-to-end security test, `test_app_escapes_hostile_name_and_writes_nothing_by_default`, **passed**. The test run therefore did not skip the app test.

## Manual application smoke test

The project owner confirmed successful manual checks of the updated Streamlit application, including:

- Arabic/English language switching.
- Patient-input and prediction flow using test inputs.
- SHAP explanation display.
- Performance, cross-validation, hold-out, balancing and diagnostic sections.
- Dataset/EDA and encoded-dataset views.
- Case-log operations, including adding/removing records and aggregate/comparison views.
- PDF report generation/download and error-path behavior.

These are owner-reported manual checks, not an independently automated browser test.

## Scope and caveats

- No model retraining was performed as part of this documentation/release packaging step.
- The one skipped symlink test is an environment limitation, not a failing assertion.
- The application is an educational demonstration using a small public survey dataset; it is not clinically validated and must not be used for diagnosis or medical decisions.
