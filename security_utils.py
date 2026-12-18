"""Input-handling and storage-safety helpers for the Streamlit demo.

Everything here is pure (no Streamlit import) so it can be unit-tested.

Privacy defaults: nothing is written to disk and patient names are never
persisted unless the operator opts in through environment variables.
"""

from __future__ import annotations

import copy
import math
from datetime import datetime
import html
import json
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

MAX_NAME_LENGTH = 60
VALID_DECISIONS = {"high", "low", "floor", "ood"}

# Control characters plus invisible bidi override/isolate marks, which can be
# used to visually reorder text in logs, PDFs and tables.
_CONTROL_CHARS = re.compile(
    "[\x00-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]"
)
_SLUG_CHARS = re.compile(r"[^A-Za-z0-9_-]+")
_TRUTHY = {"1", "true", "yes", "on"}


# --- text handling ----------------------------------------------------------
def clean_name(raw: Any, max_len: int = MAX_NAME_LENGTH) -> str:
    """Normalise a free-text patient name: no control/bidi chars, collapsed spaces, capped length."""
    text = unicodedata.normalize("NFKC", "" if raw is None else str(raw))
    text = _CONTROL_CHARS.sub("", text)
    return " ".join(text.split())[:max_len]


def esc(value: Any) -> str:
    """HTML-escape any value (text and attribute contexts)."""
    return html.escape("" if value is None else str(value), quote=True)


def js_string(value: Any) -> str:
    """JSON string literal that is safe to embed inside an inline <script> block.

    ``json.dumps`` alone does not stop ``</script>`` from closing the block, so
    the characters that matter to the HTML parser are written as \\u escapes.
    """
    text = json.dumps("" if value is None else str(value), ensure_ascii=False)
    for char, escaped in (("<", "\\u003c"), (">", "\\u003e"), ("&", "\\u0026"),
                          ("\u2028", "\\u2028"), ("\u2029", "\\u2029")):
        text = text.replace(char, escaped)
    return text


def safe_pdf_filename(name: str, prefix: str = "lung_risk", max_slug: int = 40) -> str:
    """ASCII-only download file name derived from the patient name (never a path)."""
    slug = _SLUG_CHARS.sub("_", clean_name(name)).strip("_")[:max_slug].strip("_") or "patient"
    return f"{prefix}_{slug}.pdf"


# --- filesystem safety --------------------------------------------------------
def resolve_inside(base: Path, filename: str) -> Path:
    """Return ``base / filename`` only if it is a plain file name that stays inside ``base``.

    Rejects empty names, NUL bytes, absolute paths, separators, ``..`` and symlink escapes.
    """
    if not isinstance(filename, str) or not filename or "\x00" in filename:
        raise ValueError("invalid file name")
    if filename in {".", ".."} or "/" in filename or "\\" in filename or Path(filename).is_absolute():
        raise ValueError("file name must not contain path components")
    base_resolved = Path(base).resolve()
    target = (base_resolved / filename).resolve()
    if target.parent != base_resolved:
        raise ValueError("path escapes the storage directory")
    return target


def delete_stored_file(base: Path, filename: Any) -> bool:
    """Delete ``filename`` inside ``base``; silently refuse anything unsafe. True if a file was removed."""
    try:
        target = resolve_inside(base, filename)
    except ValueError:
        return False
    if target.is_file():
        target.unlink()
        return True
    return False


# --- storage policy ------------------------------------------------------------
@dataclass(frozen=True)
class StorageConfig:
    persist_cases: bool = False   # write submissions/saved_cases.json
    save_pdfs: bool = False       # write a PDF copy of every submitted report
    store_names: bool = False     # keep the patient name in persisted cases


def _flag(environ: Mapping[str, str], key: str) -> bool:
    return environ.get(key, "").strip().lower() in _TRUTHY


def storage_config(environ: Mapping[str, str] | None = None) -> StorageConfig:
    env = os.environ if environ is None else environ
    return StorageConfig(
        persist_cases=_flag(env, "LUNG_APP_PERSIST_CASES"),
        save_pdfs=_flag(env, "LUNG_APP_SAVE_PDFS"),
        store_names=_flag(env, "LUNG_APP_STORE_NAMES"),
    )


def sanitize_for_storage(record: dict, store_names: bool) -> dict:
    """Copy of a case record that is safe to write to disk (name removed unless opted in)."""
    out = copy.deepcopy(record)
    inputs = out.get("inputs", {})
    inputs["NAME"] = clean_name(inputs.get("NAME")) if store_names else ""
    return out


def validate_saved_cases(data: Any, pdf_dir: Path) -> list[dict]:
    """Validate persisted cases as untrusted input; discard malformed records.

    The accepted schema mirrors the app's current feature set. Numeric fields
    are range-checked, timestamps are parsed, and PDF references must be plain
    PDF basenames contained by ``pdf_dir``.
    """
    if not isinstance(data, list):
        return []

    binary_features = {
        "SMOKING", "YELLOW_FINGERS", "ANXIETY", "PEER_PRESSURE",
        "CHRONIC_DISEASE", "FATIGUE", "ALLERGY", "WHEEZING",
        "ALCOHOL_CONSUMING", "COUGHING", "SHORTNESS_OF_BREATH",
        "SWALLOWING_DIFFICULTY", "CHEST_PAIN",
    }
    allowed_features = binary_features | {"AGE", "GENDER", "SYMPTOM_COUNT"}

    def finite_probability(value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("probability must be numeric")
        number = float(value)
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise ValueError("probability out of range")
        return number

    valid: list[dict] = []
    for item in data:
        try:
            if not isinstance(item, dict) or item.get("decision") not in VALID_DECISIONS:
                continue
            if isinstance(item.get("id"), bool) or not isinstance(item.get("id"), int) or item["id"] <= 0:
                continue
            timestamp = item["time"]
            if not isinstance(timestamp, str):
                continue
            datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S")

            inputs = item["inputs"]
            if not isinstance(inputs, dict):
                continue
            if (isinstance(inputs.get("AGE"), bool) or not isinstance(inputs.get("AGE"), int)
                    or isinstance(inputs.get("GENDER"), bool) or not isinstance(inputs.get("GENDER"), int)):
                continue
            age, gender = inputs["AGE"], inputs["GENDER"]
            if not 1 <= age <= 120 or gender not in (0, 1):
                continue

            clean_inputs = {"NAME": clean_name(inputs.get("NAME")), "AGE": age, "GENDER": gender}
            for feature in binary_features:
                value = inputs.get(feature)
                if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1):
                    raise ValueError("invalid binary feature")
                clean_inputs[feature] = int(value)
            count = sum(clean_inputs[k] for k in binary_features)
            stored_count = item["count"]
            if isinstance(stored_count, bool) or not isinstance(stored_count, int) or stored_count != count:
                continue

            probability = finite_probability(item["probability"])
            display = finite_probability(item["display"])
            top = item["top"]
            if not isinstance(top, list) or len(top) > 5:
                continue
            clean_top = []
            for pair in top:
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ValueError("invalid explanation pair")
                feature, value = pair
                if feature not in allowed_features:
                    raise ValueError("unknown explanation feature")
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                    raise ValueError("invalid explanation value")
                clean_top.append([str(feature), float(value)])

            record = {
                "id": int(item["id"]), "time": timestamp,
                "inputs": clean_inputs, "probability": probability,
                "display": display, "count": count,
                "decision": item["decision"], "top": clean_top,
            }
            pdf_file = item.get("pdf_file")
            if pdf_file is not None:
                try:
                    if not isinstance(pdf_file, str) or not pdf_file.lower().endswith(".pdf"):
                        raise ValueError("invalid PDF reference")
                    pdf_path = resolve_inside(pdf_dir, pdf_file)
                    if not pdf_path.is_file():
                        raise ValueError("stale PDF reference")
                    record["pdf_file"] = pdf_file
                except (ValueError, OSError):
                    pass  # preserve the case, but discard the unsafe/stale file link
            valid.append(record)
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    return valid
