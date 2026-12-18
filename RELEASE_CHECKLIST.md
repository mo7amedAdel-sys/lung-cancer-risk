# Pre-publication checklist

## Verified for this release candidate

- [x] Install runtime and development requirements in a clean Python 3.13 environment.
- [x] Run the automated suite: 32 passed, 1 platform-dependent symlink test skipped, 0 failed. The Streamlit end-to-end security test passed.
- [x] Launch `streamlit run app.py` and complete the owner-reported manual smoke test in English and Arabic, including prediction, SHAP, diagnostics, case log and PDF flow.
- [x] Confirm privacy-by-default behavior is covered by automated tests; persistent case/PDF/name storage remains opt-in.
- [x] Review the contributor attribution in `CONTRIBUTORS.md` and preserve the distinction between original team work and later fork improvements.
- [x] Include source code, dataset, trained artifacts, tests, notebook, report (PDF/DOCX), and defence Q&A (PDF/DOCX) in the release archive.

## Still requires repository-owner review before public release

- [ ] Verify the full original contributor history on the live GitHub fork; the supplied export's Git history is shallow.
- [ ] Confirm no secrets, patient data, local submissions, or generated cache files are staged in the actual Git working tree.
- [ ] Review the final Git diff and approve it explicitly.
- [ ] Only after approval, create a commit and push the approved branch.

No commit or push is part of this release-candidate preparation.
