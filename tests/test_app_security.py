"""Security tests: escaping, path safety, storage defaults, and an end-to-end app check."""
import json
import os
from pathlib import Path

import pytest

import security_utils as su

ROOT = Path(__file__).resolve().parent.parent
XSS = "<img src=x onerror=alert(1)>"


# --- escaping ----------------------------------------------------------------
def test_esc_neutralises_markup_and_quotes():
    out = su.esc(f"{XSS}\"'&")
    assert "<" not in out and ">" not in out and '"' not in out and "'" not in out
    assert "&lt;img" in out and "&amp;" in out


def test_js_string_cannot_close_a_script_block():
    payload = "</script><script>alert(1)</script>\u2028"
    literal = su.js_string(payload)
    assert "</" not in literal and "<" not in literal and "\u2028" not in literal
    assert json.loads(literal) == payload  # still round-trips as a JS/JSON string


def test_clean_name_strips_control_and_bidi_and_caps_length():
    messy = "  Ali\x00\u202e  \n\tHassan\u200b  " + "x" * 200
    out = su.clean_name(messy)
    assert "\x00" not in out and "\u202e" not in out and "\u200b" not in out
    assert out.startswith("Ali Hassan") and len(out) == su.MAX_NAME_LENGTH
    assert su.clean_name(None) == ""


# --- file names / paths ------------------------------------------------------
@pytest.mark.parametrize("name", ["../../etc/passwd", "..\\evil", "/etc/passwd", "a/b.pdf",
                                  "..", ".", "", "x\x00.pdf"])
def test_resolve_inside_rejects_unsafe_names(tmp_path, name):
    with pytest.raises(ValueError):
        su.resolve_inside(tmp_path, name)


def test_resolve_inside_accepts_plain_name_and_rejects_symlink_escape(tmp_path):
    assert su.resolve_inside(tmp_path, "ok.pdf") == tmp_path.resolve() / "ok.pdf"
    outside = tmp_path.parent / "outside_target.pdf"
    outside.write_bytes(b"secret")
    link = tmp_path / "link.pdf"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(ValueError):
        su.resolve_inside(tmp_path, "link.pdf")


def test_delete_stored_file_never_deletes_outside_the_directory(tmp_path):
    store = tmp_path / "submissions"; store.mkdir()
    victim = tmp_path / "victim.txt"; victim.write_text("keep me")
    assert su.delete_stored_file(store, "../victim.txt") is False
    assert victim.exists()
    (store / "a.pdf").write_bytes(b"x")
    assert su.delete_stored_file(store, "a.pdf") is True
    assert su.delete_stored_file(store, 123) is False


def test_safe_pdf_filename_is_plain_ascii():
    for raw in ["../../etc/passwd", "أحمد محمد", XSS, "", "a" * 500]:
        name = su.safe_pdf_filename(raw)
        assert name.endswith(".pdf") and name.startswith("lung_risk_")
        assert all(c.isascii() and (c.isalnum() or c in "_-.") for c in name)
        assert len(name) <= 60


# --- privacy defaults --------------------------------------------------------
def test_storage_is_off_by_default_and_opt_in_works():
    assert su.storage_config({}) == su.StorageConfig(False, False, False)
    on = su.storage_config({"LUNG_APP_PERSIST_CASES": "1", "LUNG_APP_SAVE_PDFS": "true",
                            "LUNG_APP_STORE_NAMES": "YES"})
    assert on == su.StorageConfig(True, True, True)
    assert su.storage_config({"LUNG_APP_PERSIST_CASES": "0"}).persist_cases is False


def test_names_are_removed_from_persisted_records_unless_opted_in():
    record = {"inputs": {"NAME": "Ali", "AGE": 50}, "id": 1}
    assert su.sanitize_for_storage(record, store_names=False)["inputs"]["NAME"] == ""
    assert su.sanitize_for_storage(record, store_names=True)["inputs"]["NAME"] == "Ali"
    assert record["inputs"]["NAME"] == "Ali"  # original untouched


def _case(**over):
    features = [
        "SMOKING", "YELLOW_FINGERS", "ANXIETY", "PEER_PRESSURE", "CHRONIC_DISEASE",
        "FATIGUE", "ALLERGY", "WHEEZING", "ALCOHOL_CONSUMING", "COUGHING",
        "SHORTNESS_OF_BREATH", "SWALLOWING_DIFFICULTY", "CHEST_PAIN",
    ]
    inputs = {"NAME": "A", "GENDER": 1, "AGE": 40, **{name: 0 for name in features}}
    inputs["SMOKING"] = 1
    base = {"id": 1, "time": "2026-01-01 10:00:00", "inputs": inputs,
            "probability": 0.9, "display": 0.9, "count": 1, "decision": "high", "top": [["AGE", 0.1]]}
    base.update(over)
    return base


def test_validate_saved_cases_drops_bad_records_and_unsafe_pdf_links(tmp_path):
    (tmp_path / "ok.pdf").write_bytes(b"pdf")
    data = [
        _case(pdf_file="../../etc/passwd"),                    # kept, link removed
        _case(id=2, pdf_file="ok.pdf"),                        # kept with existing link
        _case(id=3, decision="<script>"),                      # dropped
        _case(id=4, inputs={"NAME": "A", "GENDER": 1, "AGE": 999}),  # dropped
        "not a dict", {"id": "x"},                             # dropped
    ]
    out = su.validate_saved_cases(data, tmp_path)
    assert [c["id"] for c in out] == [1, 2]
    assert "pdf_file" not in out[0] and out[1]["pdf_file"] == "ok.pdf"
    assert su.validate_saved_cases({"not": "a list"}, tmp_path) == []


# --- end-to-end: the real app with a hostile name -----------------------------
def test_app_escapes_hostile_name_and_writes_nothing_by_default():
    pytest.importorskip("streamlit")
    for var in ("LUNG_APP_PERSIST_CASES", "LUNG_APP_SAVE_PDFS", "LUNG_APP_STORE_NAMES"):
        os.environ.pop(var, None)
    from streamlit.testing.v1 import AppTest

    before = (ROOT / "submissions").exists()
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception
    at.sidebar.text_input(key="patient_name_w").set_value(XSS).run()
    at.sidebar.button(key="submit_btn").click().run()
    assert not at.exception

    html_blobs = [m.value for m in at.markdown]
    assert any("&lt;img" in b for b in html_blobs), "escaped name should be rendered"
    assert not any(XSS in b for b in html_blobs), "raw hostile markup reached st.markdown"
    assert (ROOT / "submissions").exists() == before, "app wrote to disk by default"
