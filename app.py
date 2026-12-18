"""Streamlit demo: lung cancer risk from a symptom survey, with SHAP explanations."""

from __future__ import annotations

import base64
import hashlib
import json
from datetime import datetime
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
import streamlit.components.v1 as components
from matplotlib.figure import Figure

from security_utils import (
    MAX_NAME_LENGTH,
    clean_name,
    delete_stored_file,
    esc,
    js_string,
    resolve_inside,
    safe_pdf_filename,
    sanitize_for_storage,
    storage_config,
    validate_saved_cases,
)

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
SUBMISSIONS = ROOT / "submissions"
CASES_FILE = SUBMISSIONS / "saved_cases.json"
# Privacy by default: nothing is written to disk unless enabled via environment variables
# (LUNG_APP_PERSIST_CASES, LUNG_APP_SAVE_PDFS, LUNG_APP_STORE_NAMES). See README.
STORAGE = storage_config()

st.set_page_config(
    page_title="Lung Cancer Risk — Survey Classifier",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

lang = st.sidebar.selectbox("🌐 Language / اللغة", ["English", "العربية"], key="lang")
is_ar = lang == "العربية"

T = {
    "app_title": ("LUNG CANCER <span style='color:#e63946'>RISK</span>", "مخاطر <span style='color:#e63946'>سرطان الرئة</span>"),
    "header_sub": ("Survey-based classifier · Random Forest · SHAP explanations", "مصنّف مبني على استبيان · غابة عشوائية · تفسيرات SHAP"),
    "disclaimer": (
        "⚠️ <strong>Educational demo only.</strong> Trained on a 276-patient public survey. "
        "It is not a medical device and must never replace a physician's assessment.",
        "⚠️ <strong>عرض تعليمي فقط.</strong> الموديل متدرب على استبيان عام فيه 276 مريض. "
        "ده مش جهاز طبي ومش بديل عن تقييم الطبيب.",
    ),
    "sidebar_title": ("🔬 Patient input", "🔬 بيانات المريض"),
    "patient_name": ("Patient name", "اسم المريض"),
    "patient_name_ph": ("e.g. Ahmed Mohamed", "مثال: أحمد محمد"),
    "unnamed": ("Unnamed patient", "بدون اسم"),
    "submit": ("✅ Submit", "✅ إرسال"),
    "submitted_title": ("Report ready — {name} · {age} years", "التقرير جاهز — {name} · {age} سنة"),
    "submit_hint": ("Enter the patient's name, age and answers in the sidebar, then press Submit.", "اكتب اسم المريض وسنه وإجاباته في السايدبار وبعدين اضغط إرسال."),
    "wa_pdf": ("🟢 Send PDF on WhatsApp", "🟢 إرسال الـ PDF على واتساب"),
    "wa_pdf_hint": (
        "On mobile, the PDF is attached directly through the share sheet. On PC, the PDF is "
        "downloaded and WhatsApp opens — attach the downloaded file to the chat.",
        "على الموبايل الـ PDF بيتشاف تلقائياً في قائمة المشاركة. على الكمبيوتر الـ PDF بيتحمّل وواتساب بيفتح — ارفق الملف اللي اتحمّل في الشات.",
    ),
    "wa_ready": ("PDF ready to share.", "الـ PDF جاهز للمشاركة."),
    "wa_msg": (
        "Lung Cancer Risk report for {name} ({age} years) — educational demo, not a diagnosis.\n"
        "Risk score: {pct}% · Decision: {label} · Symptoms: {count}/13\nDate: {date}",
        "تقرير مخاطر سرطان الرئة لـ {name} ({age} سنة) — عرض تعليمي مش تشخيص.\n"
        "درجة الخطر: {pct}% · القرار: {label} · الأعراض: {count}/13\nالتاريخ: {date}",
    ),
    "gender": ("Gender", "النوع"),
    "male": ("Male", "ذكر"),
    "female": ("Female", "أنثى"),
    "age": ("Age", "العمر"),
    "symptoms_sec": ("Symptoms & risk factors", "الأعراض وعوامل الخطر"),
    "smoking": ("Smoking", "التدخين"),
    "yellow_fingers": ("Yellow fingers", "اصفرار الأصابع"),
    "anxiety": ("Anxiety", "القلق"),
    "peer_pressure": ("Peer pressure", "ضغط الأقران"),
    "chronic_disease": ("Chronic disease", "مرض مزمن"),
    "fatigue": ("Fatigue", "الإجهاد"),
    "allergy": ("Allergy", "الحساسية"),
    "wheezing": ("Wheezing", "أزيز التنفس"),
    "alcohol": ("Alcohol consuming", "تناول الكحول"),
    "coughing": ("Coughing", "الكحة"),
    "shortness_breath": ("Shortness of breath", "ضيق التنفس"),
    "swallowing": ("Swallowing difficulty", "صعوبة البلع"),
    "chest_pain": ("Chest pain", "ألم الصدر"),
    "symptom_count": ("Symptom count", "عدد الأعراض"),
    "yes": ("Yes", "نعم"),
    "no": ("No", "لا"),
    "live_note": ("Fill in the answers, then press Submit below.", "املأ الإجابات وبعدين اضغط إرسال تحت."),
    "placeholder": ("🔒 The result is hidden until Submit is pressed in the sidebar.", "🔒 النتيجة مخفية لحد ما تضغط إرسال في السايدبار."),
    "saved_note": ("Local persistence is enabled by the operator; saved JSON/PDF copies follow the privacy settings in README.", "التخزين المحلي مفعّل من المشغّل؛ حفظ الاسم وملفات PDF بيخضع لإعدادات الخصوصية في README."),
    "session_note": ("Nothing is saved to disk: this case lives only in this browser session.", "مفيش أي حاجة بتتحفظ على القرص: الحالة موجودة في جلسة المتصفح دي بس."),
    "save_failed": ("Could not write the submission folder — result still shown.", "تعذر الحفظ في فولدر submissions — النتيجة معروضة برضه."),
    "tab_predict": ("🔮 Prediction", "🔮 التوقع"),
    "tab_perf": ("📊 Performance", "📊 الأداء"),
    "tab_data": ("📋 Dataset & EDA", "📋 البيانات والتحليل"),
    "tab_log": ("🗂 Case log & stats", "🗂 سجل الحالات والإحصائيات"),
    "tab_fail": ("⚠️ When the model fails", "⚠️ لما الموديل يغلط"),
    "high_risk": ("HIGH RISK DETECTED", "احتمالية مرتفعة"),
    "low_risk": ("LOW RISK", "احتمالية منخفضة"),
    "cancer_prob": ("Cancer probability — <strong>{pct}%</strong>", "احتمالية الإصابة — <strong>{pct}%</strong>"),
    "threshold_line": ("decision threshold = {thr}", "حد القرار = {thr}"),
    "no_sym_text": ("No symptoms reported — probability <strong>&lt;5%</strong>", "لا توجد أعراض — الاحتمالية <strong>&lt;5%</strong>"),
    "no_sym_note": (
        "The survey covers 2–12 symptoms, so this is a low-risk floor, not a model score.",
        "الاستبيان بيغطي من 2 لـ 12 عرض، فدي أقل قيمة منخفضة مش درجة الموديل الفعلية.",
    ),
    "ood_title": ("OUTSIDE TRAINING RANGE", "خارج نطاق التدريب"),
    "ood_text": (
        "The survey only contains patients with 2–12 symptoms, so a score for <strong>{count}</strong> "
        "symptom is not comparable. Raw model score: {raw}% (not reliable).",
        "الاستبيان فيه مرضى بـ 2 لـ 12 عرض بس، فالنسبة لـ <strong>{count}</strong> عرض مش مقارنة. "
        "درجة الموديل الخام: {raw}% (غير موثوقة).",
    ),
    "risk_level": ("Risk level", "مستوى الخطر"),
    "gauge_label": ("RISK SCORE", "درجة الخطر"),
    "why": ("Why this result", "ليه النتيجة كده"),
    "increased": ("positive", "موجب"),
    "reduced": ("negative", "سالب"),
    "push_title": ("Factor push direction (SHAP)", "اتجاه تأثير العوامل (SHAP)"),
    "shap_caption": (
        "SHAP values show how much each input moved this prediction away from the dataset average: "
        "positive pushes toward cancer, negative pushes away from it. 86% of the survey's patients "
        "had cancer, so the baseline is already high — a negative value means 'less risky than "
        "average', not 'safe'.",
        "قيم SHAP بتوضح كل عامل حرّك التوقع قد إيه بعيد عن متوسط الداتا: موجب يدفع ناحية السرطان، "
        "وسالب يدفع بعيد عنه. 86% من مرضى الاستبيان كان عندهم سرطان، فالمتوسط عالي أصلاً — "
        "القيمة السالبة معناها «أقل خطراً من المتوسط» مش «آمن».",
    ),
    "kpi_no_cancer": ("P(No cancer)", "احتمالية عدم الإصابة"),
    "kpi_cancer": ("P(Cancer)", "احتمالية الإصابة"),
    "kpi_symptoms": ("Symptoms reported", "الأعراض المسجلة"),
    "save_case": ("💾 Save this case", "💾 احفظ الحالة"),
    "download_pdf": ("📄 Download PDF report", "📄 تحميل تقرير PDF"),
    "share_wa": ("🟢 Share on WhatsApp", "🟢 مشاركة على واتساب"),
    "saved_msg": ("Answers saved locally with a PDF copy.", "الإجابة اتحفظت عندك مع نسخة PDF."),
    "sub_cv": ("Cross-validation", "التحقق المتقاطع"),
    "sub_test": ("Hold-out test", "اختبار الاحتفاظ"),
    "sub_ablation": ("Balancing ablation", "تجربة الموازنة"),
    "sub_diag": ("Diagnostics", "الرسومات"),
    "cv_kpis": ("CV Accuracy", "CV F1", "CV Recall", "CV ROC-AUC", "CV AUC std"),
    "cv_kpis_ar": ("دقة CV", "F1 CV", "استدعاء CV", "ROC-AUC CV", "انحراف AUC"),
    "cv_caption": (
        "Mean of 10 stratified folds on the development set (train + validation; 234 patients). The 42-patient hold-out test set is reported separately in the next tab.",
        "متوسط 10 طيات طبقية على مجموعة التطوير (التدريب + التحقق؛ 234 حالة). مجموعة الاختبار المنفصلة (42 حالة) معروضة في التاب اللي بعدها.",
    ),
    "rep_title": ("Repeated 5×5 cross-validation", "تحقق متقاطع متكرر 5×5"),
    "col_metric": ("Metric", "المقياس"),
    "col_mean": ("Mean", "المتوسط"),
    "col_std": ("Std", "الانحراف"),
    "rep_caption": (
        "RepeatedStratifiedKFold (5 folds × 5 repeats = 25 fits) on the development set. Values show "
        "the mean and standard deviation across folds as descriptive variability, not a 95% confidence interval. "
        "Because repeated CV folds overlap, fold scores are not independent.",
        "RepeatedStratifiedKFold (5 طيات × 5 تكرارات = 25 تدريب) على بيانات التطوير. القيم تعرض المتوسط "
        "والانحراف المعياري بين الطيات كمؤشر وصفي للتباين، وليست فترة ثقة 95%؛ لأن الطيات المتكررة متداخلة وليست مستقلة.",
    ),
    "model_comparison": ("Model comparison", "مقارنة الموديلات"),
    "comparison_caption": (
        "A model that always predicts 'cancer' scores {pct}% accuracy — which is why accuracy alone is not enough on this dataset.",
        "موديل دايمًا بيتوقع «سرطان» بيحقق دقة {pct}% — وعشان كده الدقة لوحدها مش كفاية على الداتا دي.",
    ),
    "threshold_caption2": (
        "Threshold {thr:.2f} was chosen on the validation split. Confusion matrix: {tp} TP, {fp} FP, "
        "{fn} FN, {tn} TN. Probabilities are calibrated with {cal}.",
        "حد القرار {thr:.2f} اتظبط على بيانات التحقق. مصفوفة الالتباس: {tp} TP، {fp} FP، {fn} FN، "
        "{tn} TN. الاحتمالات معايرة بـ {cal}.",
    ),
    "boot_caption": (
        "Bootstrap 95% confidence intervals (2,000 resamples of the 42 test patients) — they show how "
        "wide the uncertainty is with such a small test set.",
        "فترات ثقة 95% بطريقة Bootstrap (2000 إعادة معاينة لـ 42 مريض اختبار) — بتوضح مدى عدم اليقين "
        "مع مجموعة اختبار صغيرة كده.",
    ),
    "cm_title": ("Confusion matrix", "مصفوفة الالتباس"),
    "ablation_title": ("Resampling inside each CV fold", "إعادة المعاينة داخل كل طية"),
    "selected_strategy": (
        "Selected strategy: <strong>{s}</strong>. Resampling did not beat plain training, so the imbalance "
        "is handled through threshold selection instead.",
        "الاستراتيجية المختارة: <strong>{s}</strong>. إعادة المعاينة مغلبتش التدريب العادي، فعدم التوازن "
        "اتعالج عن طريق اختيار حد القرار.",
    ),
    "threshold_note": (
        "The decision threshold is fixed at <strong>{thr:.2f}</strong>, tuned on the validation split for the "
        "best F1. Lowering it in a clinical setting would increase recall at the cost of more false alarms; "
        "it was never tuned on the test set.",
        "حد القرار ثابت على <strong>{thr:.2f}</strong> واتظبط على بيانات التحقق لأفضل F1. تقليله في "
        "الاستخدام الطبي هيزود الاستدعاء مقابل إنذارات كاذبة أكتر؛ ومظبطش على بيانات الاختبار.",
    ),
    "cost_title": ("Medical-cost analysis (validation split)", "تحليل التكلفة الطبية (بيانات التحقق)"),
    "cost_caption": (
        "Cost = (FN weight × missed cancers) + (1 × false alarms). Each weight is a hypothetical "
        "assumption about how much worse a missed cancer is than a false alarm; the best threshold is "
        "picked on validation only. The dashed line is the threshold used in the app.",
        "التكلفة = (وزن FN × حالات السرطان الفايتة) + (1 × الإنذارات الكاذبة). كل وزن افتراض عن قد إيه "
        "تفويت سرطان أسوأ من إنذار كاذب؛ وأفضل حد بيتختار على validation بس. الخط المتقطع هو الحد المستخدم في التطبيق.",
    ),
    "cost_col_ratio": ("FN:FP cost", "نسبة FN:FP"),
    "cost_col_best": ("Best threshold", "أفضل حد"),
    "cost_col_opt": ("Cost at best", "التكلفة عند الأفضل"),
    "cost_col_sel": ("Cost at {thr:.2f}", "التكلفة عند {thr:.2f}"),
    "diag_caption": (
        "Probabilities are calibrated with '{cal}' (selected by validation Brier score). SHAP values "
        "explain the underlying uncalibrated Random Forest output; they are not additive explanations "
        "of the calibrated probability shown above.",
        "الاحتمالات معايرة بـ '{cal}' (مختارة بدرجة Brier على validation). قيم SHAP تشرح مخرجات غابة "
        "عشوائية غير المعايرة؛ وليست تفسيراً جمعياً للاحتمال المعاير المعروض بالأعلى.",
    ),
    "roc_title": ("ROC and precision-recall curves", "منحنيات ROC و Precision-Recall"),
    "calib_title": ("Calibration on the validation split", "معايرة الاحتمالات على بيانات التحقق"),
    "shap_beeswarm_title": ("SHAP — per-patient impact", "SHAP — تأثير كل عامل لكل مريض"),
    "shap_bar_title": ("SHAP — global importance", "SHAP — الأهمية العامة للعوامل"),
    "raw_records": ("Raw records", "السجلات الخام"),
    "after_dedup": ("After de-duplication", "بعد إزالة التكرار"),
    "cancer_cases": ("Cancer cases", "حالات سرطان"),
    "no_cancer_cases": ("No-cancer cases", "حالات بدون سرطان"),
    "key_finding": (
        "<strong>Key finding:</strong> the target is almost a function of how many symptoms a patient "
        "reports. That is a property of this public survey, not of the model — and it is why a single "
        "symptom count predicts nearly as well as the full feature set.",
        "<strong>ملاحظة أساسية:</strong> الهدف تقريباً دالة في عدد الأعراض اللي المريض بيقولها. دي خاصية "
        "في الاستبيان العام ده مش في الموديل — وعشان كده عدد الأعراض لوحده بيتوقع تقريباً بنفس كفاءة كل الخصائص.",
    ),
    "eda_class_title": ("Class distribution", "توزيع الفئات"),
    "eda_symptom_title": ("Symptoms reported vs. diagnosis", "عدد الأعراض مقابل التشخيص"),
    "encoded_dataset": ("Encoded dataset", "البيانات بعد الترميز"),
    "log_title": ("Cases (this session)", "الحالات (الجلسة الحالية)"),
    "log_caption": (
        "Submitted cases stay in this session only and are not written to disk by default. The operator can opt in to saving cases and PDFs (see README). Demo cases are never saved.",
        "الحالات المرسلة بتفضل في الجلسة دي بس ومش بتتكتب على القرص تلقائياً. المشغّل يقدر يفعّل حفظ الحالات والـ PDF (شوف README). الحالات التجريبية عمرها ما بتتحفظ.",
    ),
    "empty_log": (
        "No saved cases yet. Press Submit in the Prediction tab, or load demo cases below.",
        "لسه مفيش حالات محفوظة. اضغط إرسال في تاب التوقع، أو حمّل حالات تجريبية من تحت.",
    ),
    "load_demo": ("🎬 Load 4 demo cases", "🎬 تحميل 4 حالات تجريبية"),
    "clear_log": ("🗑 Clear log", "🗑 مسح السجل"),
    "remove_case": ("Remove case", "حذف حالة"),
    "compare_title": ("Compare two cases", "مقارنة حالتين"),
    "choose_a": ("Case A", "الحالة أ"),
    "choose_b": ("Case B", "الحالة ب"),
    "agg_title": ("Aggregate statistics", "إحصائيات مجمعة"),
    "agg_total": ("Saved cases", "الحالات المحفوظة"),
    "agg_mean": ("Mean risk score", "متوسط درجة الخطر"),
    "agg_high": ("High-risk", "مرتفعة الخطر"),
    "agg_low": ("Low-risk / floor", "منخفضة"),
    "agg_ood": ("Outside range", "خارج النطاق"),
    "common_symptoms": ("Most frequently reported factors", "أكثر العوامل تكراراً"),
    "agg_chart": ("Risk score per saved case", "درجة الخطر لكل حالة محفوظة"),
    "need_two": ("Save at least two cases to compare them.", "احفظ حالتين على الأقل عشان تقارنهم."),
    "demo_patient": ("Demo patient", "مريض تجريبي"),
    "cases_col": ("Case", "الحالة"),
    "time_col": ("Time", "الوقت"),
    "fail_title": ("When the model fails", "لما الموديل يغلط"),
    "fail_intro": (
        "Errors are shown openly instead of hidden. This page lists the test-set mistakes at the "
        "validation-tuned threshold and the structural blind spots behind them.",
        "الأخطاء معروضة بوضوح مش مخفية. الصفحة دي بتوضح أخطاء مجموعة الاختبار عند حد القرار اللي اتظبط "
        "على validation، والأسباب الهيكلية وراها.",
    ),
    "fail_kpi_errors": ("Test errors", "أخطاء الاختبار"),
    "fail_kpi_fn": ("False negatives (missed)", "سلبيات كاذبة (فايتة)"),
    "fail_kpi_fp": ("False positives (false alarms)", "إيجابيات كاذبة (إنذار كاذب)"),
    "fail_kpi_val": ("Validation errors", "أخطاء التحقق"),
    "fail_table_title": ("Misclassified test patients", "مرضى الاختبار اللي الموديل غلط فيهم"),
    "col_age": ("Age", "العمر"),
    "col_gender": ("Gender", "النوع"),
    "col_count": ("Symptoms", "عدد الأعراض"),
    "col_factors": ("Reported factors", "العوامل المسجلة"),
    "col_true": ("True label", "الحقيقة"),
    "col_prob": ("Probability", "الاحتمالية"),
    "col_pred": ("Predicted", "التوقع"),
    "col_type": ("Error type", "نوع الخطأ"),
    "fail_none": ("No test-set errors at this threshold.", "مفيش أخطاء في مجموعة الاختبار عند الحد ده."),
    "fail_fn_none": ("No missed cancers in the test set at this threshold.", "مفيش حالات سرطان فايتة في مجموعة الاختبار عند الحد ده."),
    "fail_insight": (
        "<strong>Reading the errors:</strong> both mistakes are healthy patients whom the model ranked "
        "above the threshold. In this survey the label closely follows the symptom count, so healthy "
        "patients with many reported symptoms sit exactly where the model expects cancer. They are the "
        "price of keeping recall at 100% (zero missed cancers).",
        "<strong>قراءة الأخطاء:</strong> الخطأين عبارة عن مرضى أصحاء الموديل حطهم فوق الحد. في الاستبيان "
        "ده التشخيص مرتبط جداً بعدد الأعراض، فالأصحاء اللي بيقولوا أعراض كتير بيقعوا بالظبط في المنطقة "
        "اللي الموديل متوقع فيها سرطان. ده هو الثمن مقابل إن الاستدعاء 100% (صفر سرطان فايت).",
    ),
    "blind_title": ("Known blind spots", "نقاط الضعف المعروفة"),
    "blind_1": (
        "<strong>0–1 symptoms:</strong> the training survey has no such patients, so raw scores there are "
        "extrapolation — the app shows a &lt;5% floor for 0 symptoms and an amber warning for 1 symptom.",
        "<strong>0–1 عرض:</strong> الاستبيان مفيهوش مرضى كده، فأي درجة هناك استنتاج خارج النطاق — التطبيق "
        "بيعرض أقل من 5% لما مفيش أعراض، وتحذير برتقالي لعرض واحد.",
    ),
    "blind_2": (
        "<strong>The label mirrors the symptom count:</strong> most remaining errors sit on the boundary "
        "between many symptoms and no cancer.",
        "<strong>التشخيص متساوي تقريباً مع عدد الأعراض:</strong> أغلب الأخطاء المتبقية على الحد بين أعراض كتير وعدم وجود سرطان.",
    ),
    "blind_3": (
        "<strong>Only 6 healthy patients in the test set:</strong> one false alarm moves specificity by "
        "about 17 points, which is why bootstrap intervals are shown for selected held-out test metrics.",
        "<strong>6 مرضى أصحاء بس في مجموعة الاختبار:</strong> إنذار كاذب واحد بيحرك الـ specificity حوالي "
        "17 نقطة، وعشان كده فترات الثقة بتُعرض جنب كل رقم رئيسي.",
    ),
    "threshold_used": (
        "Threshold used: {thr:.2f} (validation-tuned best-F1, never tuned on the test set).",
        "الحد المستخدم: {thr:.2f} (أفضل F1 من validation، ومظبطش على الاختبار).",
    ),
    "fail_factors": ("Reported", "مسجل"),
}


def t(key: str, **kwargs) -> str:
    en, ar = T[key]
    text = ar if is_ar else en
    return text.format(**kwargs) if kwargs else text


FEATURE_KEYS = {
    "AGE": "age", "GENDER": "gender", "SYMPTOM_COUNT": "symptom_count",
    "SMOKING": "smoking", "YELLOW_FINGERS": "yellow_fingers", "ANXIETY": "anxiety",
    "PEER_PRESSURE": "peer_pressure", "CHRONIC_DISEASE": "chronic_disease",
    "FATIGUE": "fatigue", "ALLERGY": "allergy", "WHEEZING": "wheezing",
    "ALCOHOL_CONSUMING": "alcohol", "COUGHING": "coughing",
    "SHORTNESS_OF_BREATH": "shortness_breath", "SWALLOWING_DIFFICULTY": "swallowing",
    "CHEST_PAIN": "chest_pain",
}


def feature_label(feature: str) -> str:
    return t(FEATURE_KEYS[feature]) if feature in FEATURE_KEYS else feature.replace("_", " ").title()


rtl_css = """
.stApp{direction:rtl;}
[data-testid="stSidebar"]{direction:rtl;}
.stApp, .stApp *{font-family:'Cairo','Nunito',sans-serif!important;}
""" if is_ar else ""

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@300;400;600;700;800;900&family=Cairo:wght@400;600;700;800&display=swap');
:root{--bg:#0e1117;--surface:#161b25;--surface2:#1e2535;--border:#2a3347;
      --accent:#e63946;--accent2:#00c9a7;--text:#dce6f0;--muted:#6a7d96;}
html{font-size:17px!important;}
html,body,[class*="css"]{font-family:'Nunito',sans-serif;background:var(--bg)!important;color:var(--text);}
.stApp{background:var(--bg)!important;}
.stMainBlockContainer,.main .block-container,[data-testid="stMainBlockContainer"]{
    padding:4.2rem 2rem 2rem!important;max-width:100%!important;}
[data-testid="stSidebar"]{background:var(--surface)!important;border-right:1px solid var(--border);}
[data-testid="stSidebar"] *{color:var(--text)!important;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.55rem;}
[data-testid="stSidebar"] label{font-size:.82rem!important;letter-spacing:.05em;
    text-transform:uppercase;color:var(--muted)!important;font-weight:700!important;margin-bottom:0!important;}
[data-testid="stSidebar"] .stRadio>div{gap:.4rem;}
[data-testid="stSidebar"] input{font-size:.95rem!important;}
.st-key-predwrap{max-width:100%;margin:0 auto;}
.placeholder{background:var(--surface);border:1px dashed var(--border);border-radius:16px;
    padding:44px 24px;text-align:center;color:var(--muted);font-size:1.1rem;line-height:1.7;}
.stTabs [data-baseweb="tab-list"]{background:var(--surface)!important;border-radius:10px;
    padding:5px;gap:5px;border:1px solid var(--border);width:100%;max-width:100%;flex-wrap:wrap;}
.stTabs [data-baseweb="tab"]{font-weight:700!important;font-size:.92rem!important;
    letter-spacing:.04em;color:var(--muted)!important;background:transparent!important;
    border-radius:8px!important;padding:10px 18px!important;border:none!important;}
.stTabs [aria-selected="true"]{background:var(--accent)!important;color:white!important;}
[data-testid="stDataFrame"]{border-radius:10px;overflow:hidden;}
.kpi{background:var(--surface);border:1px solid var(--border);border-radius:14px;
     padding:20px 22px;text-align:center;}
.kpi .lbl{font-size:.77rem;font-weight:700;letter-spacing:.12em;text-transform:uppercase;
          color:var(--muted);margin-bottom:6px;}
.kpi .val{font-family:'Nunito','Cairo',sans-serif;font-weight:800;font-size:2.5rem;color:var(--accent2);line-height:1.1;}
.kpi .val.danger{color:var(--accent);}
.result{border-radius:16px;padding:22px 26px;text-align:center;max-width:100%;margin:0 auto;}
.result.high{background:linear-gradient(135deg,#3a0a0e,#5c1016);border:1px solid var(--accent);}
.result.low{background:linear-gradient(135deg,#022e28,#034a3e);border:1px solid var(--accent2);}
.result .lbl{font-family:'Nunito','Cairo',sans-serif;font-weight:800;font-size:2rem;letter-spacing:.04em;line-height:1.25;}
.result .sub{font-size:1rem;opacity:.85;margin-top:6px;}
.sec{font-family:'Nunito','Cairo',sans-serif;font-weight:800;font-size:1.4rem;letter-spacing:.02em;
     border-bottom:2px solid var(--border);padding-bottom:6px;margin:6px 0 14px;}
.factor{display:flex;justify-content:space-between;align-items:center;
        background:var(--surface);border:1px solid var(--border);border-radius:10px;
        padding:9px 14px;margin-bottom:8px;font-size:.95rem;}
.factor .name{font-weight:700;}
.pill{border-radius:20px;padding:3px 12px;font-size:.82rem;font-weight:700;}
.pill.up{background:rgba(230,57,70,.18);color:#f08080;}
.pill.down{background:rgba(0,201,167,.16);color:#4fe0c4;}
.pushrow{display:flex;align-items:center;gap:10px;direction:ltr;margin-bottom:9px;font-size:.92rem;}
.pushname{width:34%;font-weight:700;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.pushbar{position:relative;flex:1;height:14px;background:#1e2535;border-radius:7px;}
.pushaxis{position:absolute;left:50%;top:-3px;bottom:-3px;width:1px;background:#2a3347;}
.pushfill{position:absolute;top:0;height:100%;border-radius:6px;}
.pushfill.up{left:50%;background:#e63946;}
.pushfill.down{right:50%;background:#00c9a7;}
.pushval{width:70px;text-align:right;color:#6a7d96;font-variant-numeric:tabular-nums;}
.stButton > button,.stDownloadButton > button,.stLinkButton > a{background:linear-gradient(135deg,var(--accent),#b5121f)!important;
    color:white!important;border:none!important;border-radius:10px!important;
    font-family:'Nunito','Cairo',sans-serif!important;font-weight:800!important;font-size:1.05rem!important;
    letter-spacing:.03em!important;box-shadow:0 4px 18px rgba(230,57,70,.3)!important;}
.stLinkButton > a{background:linear-gradient(135deg,#128c4a,#0b6b37)!important;}
.stButton > button:hover,.stDownloadButton > button:hover{opacity:.88;}
@media (max-width:640px){
  html{font-size:16px!important;}
  .stMainBlockContainer,.main .block-container,[data-testid="stMainBlockContainer"]{padding:3.8rem .7rem 1rem!important;}
  .kpi{padding:12px 10px;}
  .kpi .val{font-size:1.8rem;}
  .result .lbl{font-size:1.6rem;}
  .result{padding:14px 12px;}
  .pushname{width:40%;}
  .sec{font-size:1.2rem;}
}
</style>
""" + (f"<style>{rtl_css}</style>" if rtl_css else ""),
    unsafe_allow_html=True,
)


@st.cache_resource
def load_assets():
    model = joblib.load(ASSETS / "model.pkl")
    raw_model = joblib.load(ASSETS / "raw_model.pkl")
    features = joblib.load(ASSETS / "feature_names.pkl")
    symptoms = joblib.load(ASSETS / "symptom_cols.pkl")
    metrics = json.loads((ASSETS / "metrics.json").read_text(encoding="utf-8"))
    explainer = shap.TreeExplainer(raw_model)
    return model, features, symptoms, metrics, explainer


model, FEATURES, SYMPTOMS, metrics, explainer = load_assets()
threshold_default = float(metrics["thresholds_from_validation"]["best_f1"])


def shap_contributions(row: pd.DataFrame) -> pd.Series:
    values = explainer.shap_values(row)
    if isinstance(values, list):
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[..., 1]
    return pd.Series(values.ravel(), index=row.columns)


def compute_case(inputs: dict) -> dict:
    row = pd.DataFrame([inputs])[["GENDER", "AGE"] + SYMPTOMS]
    row["SYMPTOM_COUNT"] = row[SYMPTOMS].sum(axis=1)
    row = row[FEATURES]
    probability = float(model.predict_proba(row)[0, 1])
    count = int(row["SYMPTOM_COUNT"].iloc[0])
    no_symptoms = count == 0
    outside_range = count == 1
    display = 0.02 if no_symptoms else probability
    if no_symptoms:
        decision, colour = "floor", "#00c9a7"
    elif outside_range:
        decision, colour = "ood", "#f4a261"
    elif probability >= threshold_default:
        decision, colour = "high", "#e63946"
    else:
        decision, colour = "low", "#00c9a7"
    contribution = shap_contributions(row).sort_values(key=np.abs, ascending=False)
    return {
        "inputs": dict(inputs), "probability": probability, "display": display,
        "count": count, "decision": decision, "colour": colour,
        "contribution": contribution, "row": row,
    }


def gauge_svg(value: float, colour: str, text: str) -> str:
    radius = 70
    length = np.pi * radius
    offset = length * (1 - max(0.0, min(1.0, value)))
    label = t("gauge_label")
    return f"""
<div style="display:flex;justify-content:center;margin-top:12px">
<svg viewBox="0 0 200 126" width="290" style="max-width:100%;overflow:visible">
  <path d="M 30 100 A 70 70 0 0 1 170 100" fill="none" stroke="#1e2535" stroke-width="16" stroke-linecap="round"/>
  <path d="M 30 100 A 70 70 0 0 1 170 100" fill="none" stroke="{colour}" stroke-width="16"
        stroke-linecap="round" stroke-dasharray="{length:.1f}" stroke-dashoffset="{offset:.1f}"
        style="transition:stroke-dashoffset .6s ease, stroke .3s ease"/>
  <text x="100" y="92" text-anchor="middle" font-size="26" font-weight="800" fill="{colour}"
        font-family="'Nunito','Cairo',sans-serif">{text}</text>
  <text x="100" y="118" text-anchor="middle" font-size="10" fill="#6a7d96" letter-spacing="1">{label}</text>
</svg></div>"""


def push_chart(contribution: pd.Series) -> str:
    top = contribution.head(5)
    max_abs = max(float(top.abs().max()), 1e-9)
    rows = []
    for feature, value in top.items():
        width = min(50.0, abs(float(value)) / max_abs * 50.0)
        direction = "up" if value > 0 else "down"
        rows.append(
            f"<div class='pushrow'><div class='pushname'>{feature_label(feature)}</div>"
            f"<div class='pushbar'><div class='pushaxis'></div>"
            f"<div class='pushfill {direction}' style='width:{width:.1f}%'></div></div>"
            f"<div class='pushval'>{float(value):+.3f}</div></div>"
        )
    return (
        f"<div style='background:#161b25;border:1px solid #2a3347;border-radius:10px;"
        f"padding:16px 20px;margin:14px auto;max-width:100%'>"
        f"<div style='font-size:.7rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;"
        f"color:#6a7d96;margin-bottom:8px'>{t('push_title')}</div>{''.join(rows)}</div>"
    )


def decision_text(decision: str, probability: float, display: float) -> tuple[str, str]:
    if decision == "floor":
        return "LOW RISK", "<5%"
    if decision == "ood":
        return "OUTSIDE RANGE", f"{probability * 100:.1f}%"
    if decision == "high":
        return "HIGH RISK", f"{display * 100:.1f}%"
    return "LOW RISK", f"{display * 100:.1f}%"


def build_case_pdf(result: dict) -> bytes:
    inputs = result["inputs"]
    now = datetime.now()
    fig = Figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    left, right = 0.07, 0.93
    y = 0.95

    def line(text: str, size: float = 10.5, weight: str = "normal", color: str = "#1a1a1a", gap: float = 0.024):
        nonlocal y
        fig.text(left, y, text, fontsize=size, fontweight=weight, color=color, va="top")
        y -= gap

    line("LUNG CANCER RISK — CASE REPORT", 17, "bold", "#b5121f", 0.034)
    line(f"Generated: {now:%Y-%m-%d %H:%M}   |   Educational demo — not a medical diagnosis", 9.5, color="#555555", gap=0.032)
    line("EDUCATIONAL DEMO ONLY. This report comes from a statistical model trained on a 276-patient public", 9.5, "bold", "#8a4b00", 0.018)
    line("survey. It is not a medical device and must never replace a physician's assessment.", 9.5, "bold", "#8a4b00", 0.034)

    line("1. Patient input", 12.5, "bold", "#161b25", 0.026)
    patient = pdf_text(inputs.get("NAME") or "Unnamed patient")
    gender = "Male" if inputs["GENDER"] == 1 else "Female"
    line(f"Patient: {patient}      Gender: {gender}      Age: {inputs['AGE']}", 10.5)
    line(f"Symptoms reported: {result['count']} / 13", 10.5)
    reported = [feature_label(s) for s in SYMPTOMS if inputs.get(s, 0) == 1]
    line("Reported factors: " + (", ".join(reported) if reported else "none"), 10.5, gap=0.034)

    line("2. Result", 12.5, "bold", "#161b25", 0.026)
    if result["decision"] == "floor":
        verdict, detail = "LOW RISK - No symptoms reported (probability <5%)", (
            "The survey covers 2-12 symptoms, so this is a low-risk floor, not a model score.")
        colour = "#0a7d68"
    elif result["decision"] == "ood":
        verdict = f"OUTSIDE TRAINING RANGE - raw model score {result['probability'] * 100:.1f}% (not reliable)"
        detail = "The survey only contains patients with 2-12 symptoms; 1 symptom is outside that range."
        colour = "#a35a00"
    elif result["decision"] == "high":
        verdict = f"HIGH RISK DETECTED - cancer probability {result['display'] * 100:.1f}%"
        detail = f"Probability is above the decision threshold ({threshold_default:.2f})."
        colour = "#c1121f"
    else:
        verdict = f"LOW RISK - cancer probability {result['display'] * 100:.1f}%"
        detail = f"Probability is below the decision threshold ({threshold_default:.2f})."
        colour = "#0a7d68"
    line(verdict, 12, "bold", colour, 0.024)
    line(detail, 10, gap=0.022)
    line(f"Decision threshold: {threshold_default:.2f} (tuned on the validation split, never on the test set)", 9.5, color="#555555", gap=0.034)

    line("3. Top factors behind this result (SHAP)", 12.5, "bold", "#161b25", 0.026)
    for feature, value in result["contribution"].head(3).items():
        direction = "positive" if value > 0 else "negative"
        line(f"  - {feature_label(feature)}: {direction} ({float(value):+.3f})", 10.5, gap=0.024)
    line("SHAP values show how much each input moved this prediction away from the dataset average.", 9.5, color="#555555", gap=0.04)

    line("4. How to read this", 12.5, "bold", "#161b25", 0.026)
    for text in [
        "- The model is a calibrated Random Forest evaluated on 42 held-out patients: recall 100%, specificity 66.7%.",
        "- 86% of the survey's patients had cancer and the label closely follows the symptom count.",
        "- Probabilities are calibrated with isotonic regression and may be overconfident on new data.",
        "- This report is for learning and demonstration; any clinical decision needs a physician and real tests.",
    ]:
        line(text, 10, gap=0.022)

    fig.text(left, 0.06, "Lung Cancer Risk — Survey Classifier demo   |   Python · scikit-learn · SHAP · Streamlit",
             fontsize=8.5, color="#777777")
    buffer = BytesIO()
    fig.savefig(buffer, format="pdf")
    return buffer.getvalue()


def load_saved_cases() -> list[dict]:
    if not STORAGE.persist_cases or not CASES_FILE.exists():
        return []
    try:
        data = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return validate_saved_cases(data, SUBMISSIONS)


def persist_cases(cases: list[dict]) -> None:
    if not STORAGE.persist_cases:
        return
    SUBMISSIONS.mkdir(exist_ok=True)
    saved = [sanitize_for_storage(c, STORAGE.store_names) for c in cases if not c.get("demo")]
    tmp = CASES_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(CASES_FILE)


def next_case_id(cases: list[dict]) -> int:
    return max((int(c.get("id", 0)) for c in cases), default=0) + 1


def save_submission(record: dict, pdf_bytes: bytes) -> str | None:
    """Write the PDF copy only when explicitly enabled; the file name never contains the patient name."""
    if not STORAGE.save_pdfs:
        return None
    SUBMISSIONS.mkdir(exist_ok=True)
    digest = base64.urlsafe_b64encode(
        hashlib.sha256(pdf_bytes + record["time"].encode("utf-8")).digest()
    ).decode()[:8].replace("-", "x").replace("_", "y")
    stored_name = f"{record['time'].replace(':', '').replace(' ', '_')}_{digest}.pdf"
    resolve_inside(SUBMISSIONS, stored_name).write_bytes(pdf_bytes)
    record["pdf_file"] = stored_name
    return stored_name


def pdf_text(text: str) -> str:
    if any("\u0600" <= ch <= "\u06ff" for ch in text):
        import arabic_reshaper
        from bidi.algorithm import get_display

        return get_display(arabic_reshaper.reshape(text))
    return text


def whatsapp_pdf_share(pdf_bytes: bytes, filename: str, caption: str, button_label: str, hint: str):
    b64 = base64.b64encode(pdf_bytes).decode("ascii")
    html = f"""
<style>
  body {{ margin:0; font-family:'Nunito','Cairo',sans-serif; background:transparent; {'direction:rtl;' if is_ar else ''} }}
  #waBtn {{ background:linear-gradient(135deg,#128c4a,#0b6b37); color:#fff; border:none;
    border-radius:10px; padding:11px 16px; font-size:15px; font-weight:700; cursor:pointer;
    width:100%; box-shadow:0 4px 18px rgba(18,140,74,.3); }}
  #waMsg {{ color:#8fd6b0; font-size:11px; margin-top:6px; min-height:14px; }}
</style>
<button id="waBtn">{button_label}</button>
<div id="waMsg"></div>
<div style="color:#6a7d96;font-size:11px;margin-top:6px;line-height:1.4">{hint}</div>
<script>
  const b64 = "{b64}";
  const filename = {js_string(filename)};
  const caption = {js_string(caption)};
  function makeFile() {{
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new File([bytes], filename, {{ type: "application/pdf" }});
  }}
  document.getElementById("waBtn").onclick = async function () {{
    const file = makeFile();
    const msg = document.getElementById("waMsg");
    try {{
      if (navigator.canShare && navigator.canShare({{ files: [file] }})) {{
        await navigator.share({{ files: [file], title: filename, text: caption }});
        msg.innerText = "{t('wa_ready')}";
        return;
      }}
    }} catch (err) {{}}
    const url = URL.createObjectURL(file);
    const a = document.createElement("a");
    a.href = url; a.download = filename; document.body.appendChild(a); a.click();
    a.remove();
    const wa = "https://wa.me/?text=" + encodeURIComponent(caption + "\\n(PDF downloaded: " + filename + ")");
    window.open(wa, "_blank");
  }};
</script>
"""
    components.html(html, height=118)


st.markdown(
    f"""
<div style="display:flex;align-items:center;gap:16px;flex-wrap:wrap;overflow:visible">
  <div style="font-size:3rem;line-height:1">🫁</div>
  <div style="min-width:0">
    <div style="font-family:'Nunito','Cairo',sans-serif;font-weight:800;font-size:2.15rem;letter-spacing:.03em;
                line-height:1.25;padding:2px 0;overflow:visible;white-space:normal">
      {t('app_title')}</div>
    <div style="font-size:.9rem;color:#6a7d96;letter-spacing:.06em;text-transform:uppercase;
                line-height:1.5;margin-top:2px">
      {t('header_sub')}</div>
  </div>
</div>
<div style="background:#1e2535;border:1px solid #f4a261;border-radius:10px;padding:14px 20px;
            margin:14px 0;font-size:.98rem">
  {t('disclaimer')}
</div>
""",
    unsafe_allow_html=True,
)

if "cases" not in st.session_state:
    st.session_state.cases = load_saved_cases()

YN_LABELS = lambda value: t("yes") if value == "Yes" else t("no")

with st.sidebar:
    st.markdown(
        f"<div style='font-family:Nunito,Cairo,sans-serif;font-weight:800;font-size:1.3rem;letter-spacing:.03em;"
        f"border-bottom:1px solid #2a3347;padding-bottom:10px;margin-bottom:14px'>{t('sidebar_title')}</div>",
        unsafe_allow_html=True,
    )
    patient_name = st.text_input(
        t("patient_name"), key="patient_name_w", placeholder=t("patient_name_ph"),
        max_chars=MAX_NAME_LENGTH,
    )
    gender = st.radio(
        t("gender"), ["Male", "Female"], horizontal=True, key="gender_w",
        format_func=lambda v: t(v.lower()),
    )
    age = st.number_input(
        t("age"), min_value=1, max_value=120, value=55, step=1, key="age_w"
    )

    st.markdown(
        f"<div style='font-size:.78rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;"
        f"color:#6a7d96;margin:12px 0 8px;border-top:1px solid #2a3347;padding-top:12px'>"
        f"{t('symptoms_sec')}</div>",
        unsafe_allow_html=True,
    )

    def yn(label_key: str, key: str) -> int:
        choice = st.radio(
            t(label_key), ["Yes", "No"], index=1, horizontal=True, key=key, format_func=YN_LABELS
        )
        return 1 if choice == "Yes" else 0

    answers = {
        "SMOKING": yn("smoking", "sm"),
        "YELLOW_FINGERS": yn("yellow_fingers", "yf"),
        "ANXIETY": yn("anxiety", "ax"),
        "PEER_PRESSURE": yn("peer_pressure", "pp"),
        "CHRONIC_DISEASE": yn("chronic_disease", "cd"),
        "FATIGUE": yn("fatigue", "ft"),
        "ALLERGY": yn("allergy", "al"),
        "WHEEZING": yn("wheezing", "wh"),
        "ALCOHOL_CONSUMING": yn("alcohol", "ac"),
        "COUGHING": yn("coughing", "cg"),
        "SHORTNESS_OF_BREATH": yn("shortness_breath", "sb"),
        "SWALLOWING_DIFFICULTY": yn("swallowing", "sd"),
        "CHEST_PAIN": yn("chest_pain", "cp"),
    }
    st.caption(t("live_note"))

    inputs = {
        "NAME": clean_name(patient_name),
        "GENDER": 1 if gender == "Male" else 0, "AGE": int(age), **answers,
    }

    if st.button(t("submit"), key="submit_btn", type="primary", width="stretch"):
        result = compute_case(inputs)
        pdf_bytes = build_case_pdf(result)
        stamp = datetime.now()
        pdf_name = safe_pdf_filename(inputs["NAME"])
        record = {
            "id": next_case_id(st.session_state.cases),
            "time": stamp.strftime("%Y-%m-%d %H:%M:%S"),
            "inputs": dict(inputs),
            "probability": result["probability"],
            "display": result["display"],
            "count": result["count"],
            "decision": result["decision"],
            "top": [(str(f), float(v)) for f, v in result["contribution"].head(5).items()],
        }
        save_error = False
        try:
            stored_pdf = pdf_bytes
            if not STORAGE.store_names:
                anonymous_result = dict(result)
                anonymous_inputs = dict(result["inputs"])
                anonymous_inputs["NAME"] = ""
                anonymous_result["inputs"] = anonymous_inputs
                stored_pdf = build_case_pdf(anonymous_result)
            save_submission(record, stored_pdf)
        except (OSError, ValueError):
            save_error = True
        st.session_state.cases.append(record)
        try:
            persist_cases(st.session_state.cases)
        except OSError:
            save_error = True
        st.session_state["submission"] = {
            "inputs": dict(inputs),
            "result": result,
            "pdf": pdf_bytes,
            "pdf_name": pdf_name,
            "time": record["time"],
            "save_error": save_error,
        }
        st.rerun()

tab_predict, tab_perf, tab_data, tab_log, tab_fail = st.tabs(
    [t("tab_predict"), t("tab_perf"), t("tab_data"), t("tab_log"), t("tab_fail")]
)

with tab_predict:
    submission = st.session_state.get("submission")
    if submission is not None and submission["inputs"] != inputs:
        st.session_state["submission"] = None
        submission = None

    with st.container(key="predwrap"):
        if submission is None:
            st.markdown(
                f"<div class='placeholder'>{t('placeholder')}</div>",
                unsafe_allow_html=True,
            )
            st.caption(t("submit_hint"))
        else:
            result = submission["result"]
            probability = result["probability"]
            display = result["display"]
            count = result["count"]
            decision = result["decision"]
            contribution = result["contribution"]
            submitted_inputs = submission["inputs"]
            display_name = submitted_inputs["NAME"] or t("unnamed")

            if decision == "floor":
                st.markdown(
                    f"<div class='result low'><div class='lbl' style='color:#00c9a7'>{t('low_risk')}</div>"
                    f"<div class='sub'>{t('no_sym_text')}<br><span style='font-size:.78rem'>{t('no_sym_note')}</span>"
                    f"</div></div>",
                    unsafe_allow_html=True,
                )
                gauge_text = "<5%"
            elif decision == "ood":
                st.markdown(
                    f"<div class='result' style='background:linear-gradient(135deg,#3a2a05,#5c4408);"
                    f"border:1px solid #f4a261'>"
                    f"<div class='lbl' style='color:#f4a261'>{t('ood_title')}</div>"
                    f"<div class='sub'>{t('ood_text', count=count, raw=f'{probability * 100:.1f}')}</div></div>",
                    unsafe_allow_html=True,
                )
                gauge_text = f"{probability * 100:.1f}%"
            else:
                flagged = decision == "high"
                cls = "high" if flagged else "low"
                colour = "#e63946" if flagged else "#00c9a7"
                label = t("high_risk") if flagged else t("low_risk")
                st.markdown(
                    f"<div class='result {cls}'><div class='lbl' style='color:{colour}'>{label}</div>"
                    f"<div class='sub'>{t('cancer_prob', pct=f'{probability * 100:.1f}')}"
                    f"<br>{t('threshold_line', thr=f'{threshold_default:.2f}')}</div></div>",
                    unsafe_allow_html=True,
                )
                gauge_text = f"{display * 100:.1f}%"

            st.markdown(gauge_svg(display, result["colour"], gauge_text), unsafe_allow_html=True)
            st.markdown(push_chart(contribution), unsafe_allow_html=True)

            c1, c2, c3 = st.columns(3)
            for column, title, value in [
                (c1, t("kpi_no_cancer"), f"{(1 - display) * 100:.1f}%"),
                (c2, t("kpi_cancer"), f"{display * 100:.1f}%"),
                (c3, t("kpi_symptoms"), f"{count} / 13"),
            ]:
                column.markdown(
                    f"<div class='kpi'><div class='lbl'>{title}</div>"
                    f"<div class='val'>{value}</div></div>",
                    unsafe_allow_html=True,
                )

            share_label = decision_text(decision, probability, display)[0]
            if decision == "floor":
                share_label = "LOW RISK (<5%)"
            wa_text = t(
                "wa_msg", name=display_name, age=submitted_inputs["AGE"],
                pct=f"{display * 100:.1f}", label=share_label,
                count=count, date=submission["time"][:16],
            )
            st.markdown(
                f"<div class='result low' style='padding:11px 16px;text-align:start'>"
                f"<div class='sub' style='margin:0'>{t('submitted_title', name=esc(display_name), age=submitted_inputs['AGE'])}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
            if submission["save_error"]:
                st.warning(t("save_failed"))
            else:
                st.caption(t("saved_note") if STORAGE.persist_cases or STORAGE.save_pdfs else t("session_note"))
            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    t("download_pdf"), data=submission["pdf"], file_name=submission["pdf_name"],
                    mime="application/pdf", key="download_pdf", width="stretch",
                )
            with d2:
                whatsapp_pdf_share(
                    submission["pdf"], submission["pdf_name"], wa_text, t("wa_pdf"), t("wa_pdf_hint")
                )

with tab_perf:
    sub_cv, sub_test, sub_ablation, sub_diag = st.tabs(
        [t("sub_cv"), t("sub_test"), t("sub_ablation"), t("sub_diag")]
    )
    comparison = metrics["model_comparison_cv"]
    rf_cv = comparison["Random Forest"]

    with sub_cv:
        kpi_titles = T["cv_kpis_ar" if is_ar else "cv_kpis"]
        for column, title, value in zip(
            st.columns(5),
            kpi_titles,
            [
                rf_cv["accuracy"]["mean"], rf_cv["f1"]["mean"], rf_cv["recall"]["mean"],
                rf_cv["roc_auc"]["mean"], rf_cv["roc_auc"]["std"],
            ],
        ):
            column.markdown(
                f"<div class='kpi'><div class='lbl'>{title}</div>"
                f"<div class='val'>{value * 100:.1f}%</div></div>",
                unsafe_allow_html=True,
            )
        st.caption(t("cv_caption"))

        if "repeated_cv_5x5" in metrics:
            rep = metrics["repeated_cv_5x5"]
            st.markdown(f"<div class='sec'>{t('rep_title')}</div>", unsafe_allow_html=True)
            rep_rows = []
            for key, label in [
                ("accuracy", "Accuracy"), ("precision", "Precision"),
                ("recall", "Recall"), ("f1", "F1"), ("roc_auc", "ROC-AUC"),
            ]:
                entry = rep[key]
                rep_rows.append({
                    t("col_metric"): label,
                    t("col_mean"): f"{entry['mean'] * 100:.1f}%",
                    t("col_std"): f"{entry['std'] * 100:.1f}%",
                })
            st.dataframe(pd.DataFrame(rep_rows).set_index(t("col_metric")), width="stretch")
            st.caption(t("rep_caption"))

        st.markdown(f"<div class='sec'>{t('model_comparison')}</div>", unsafe_allow_html=True)
        table = pd.DataFrame(
            {
                name: {
                    "AUC": f"{v['roc_auc']['mean']:.3f} ± {v['roc_auc']['std']:.3f}",
                    "F1": f"{v['f1']['mean']:.3f}",
                    "Recall": f"{v['recall']['mean']:.3f}",
                    "Accuracy": f"{v['accuracy']['mean']:.3f}",
                }
                for name, v in comparison.items()
            }
        ).T
        st.dataframe(table, width="stretch")
        st.caption(t("comparison_caption", pct=f"{metrics['baseline_dummy_accuracy'] * 100:.1f}"))

    with sub_test:
        test = metrics["test_at_best_f1"]
        for column, title, key in zip(
            st.columns(6),
            ["Accuracy", "Precision", "Recall", "F1", "Specificity", "ROC-AUC"],
            ["accuracy", "precision", "recall", "f1", "specificity", "roc_auc"],
        ):
            column.markdown(
                f"<div class='kpi'><div class='lbl'>{title}</div>"
                f"<div class='val'>{test[key] * 100:.1f}%</div></div>",
                unsafe_allow_html=True,
            )
        st.caption(t(
            "threshold_caption2", thr=test["threshold"], tp=test["tp"], fp=test["fp"],
            fn=test["fn"], tn=test["tn"], cal=metrics.get("calibration_selected", "raw"),
        ))
        boot = metrics.get("test_bootstrap_ci")
        if boot:
            ci_rows = []
            for key, label in [
                ("accuracy", "Accuracy"), ("precision", "Precision"),
                ("recall", "Recall"), ("specificity", "Specificity"),
                ("f1", "F1"), ("roc_auc", "ROC-AUC"),
            ]:
                entry = boot[key]
                ci_rows.append({
                    t("col_metric"): label,
                    "95% CI (bootstrap)": f"[{entry['low'] * 100:.1f}%, {entry['high'] * 100:.1f}%]",
                })
            st.dataframe(pd.DataFrame(ci_rows).set_index(t("col_metric")), width="stretch")
            st.caption(t("boot_caption"))
        if (ASSETS / "cm.png").exists():
            st.markdown(f"<div class='sec'>{t('cm_title')}</div>", unsafe_allow_html=True)
            st.image(str(ASSETS / "cm.png"), width="stretch")

    with sub_ablation:
        st.markdown(f"<div class='sec'>{t('ablation_title')}</div>", unsafe_allow_html=True)
        ablation = pd.DataFrame(
            {
                name: {
                    "AUC": f"{v['roc_auc']['mean']:.3f}",
                    "F1": f"{v['f1']['mean']:.3f}",
                    "Recall": f"{v['recall']['mean']:.3f}",
                }
                for name, v in metrics["balancing_ablation_cv"].items()
            }
        ).T
        st.dataframe(ablation, width="stretch")
        st.caption(t("selected_strategy", s=metrics["balancing_strategy_selected"]))
        st.markdown(
            "<div style='background:#1e2535;border:1px solid #2a3347;border-radius:10px;"
            "padding:14px 18px;font-size:.88rem'>"
            f"{t('threshold_note', thr=threshold_default)}</div>",
            unsafe_allow_html=True,
        )
        cost = metrics.get("cost_analysis")
        if cost:
            st.markdown(f"<div class='sec'>{t('cost_title')}</div>", unsafe_allow_html=True)
            cost_rows = []
            for ratio, entry in cost.items():
                cost_rows.append({
                    t("cost_col_ratio"): ratio,
                    t("cost_col_best"): f"{entry['optimal_threshold']:.2f}",
                    t("cost_col_opt"): f"{entry['cost_at_optimal']} (FN {entry['fn_at_optimal']}, FP {entry['fp_at_optimal']})",
                    t("cost_col_sel", thr=threshold_default): f"{entry['cost_at_selected']} (FN {entry['fn_at_selected']}, FP {entry['fp_at_selected']})",
                })
            st.dataframe(pd.DataFrame(cost_rows).set_index(t("cost_col_ratio")), width="stretch")
            st.caption(t("cost_caption"))
            if (ASSETS / "cost_curve.png").exists():
                st.image(str(ASSETS / "cost_curve.png"), width="stretch")

    with sub_diag:
        diag_left, diag_right = st.columns(2, gap="large")
        for column, name, title in [
            (diag_left, "roc_pr.png", t("roc_title")),
            (diag_right, "calibration.png", t("calib_title")),
        ]:
            if (ASSETS / name).exists():
                column.markdown(f"**{title}**")
                column.image(str(ASSETS / name), width="stretch")

        shap_left, shap_right = st.columns(2, gap="large")
        for column, name, title in [
            (shap_left, "shap_beeswarm.png", t("shap_beeswarm_title")),
            (shap_right, "shap_bar.png", t("shap_bar_title")),
        ]:
            if (ASSETS / name).exists():
                column.markdown(f"**{title}**")
                column.image(str(ASSETS / name), width="stretch")

        st.caption(t("diag_caption", cal=metrics.get("calibration_selected", "raw")))

with tab_data:
    dataset = metrics["dataset"]
    cols = st.columns(4)
    for column, title, value in [
        (cols[0], t("raw_records"), dataset["raw_rows"]),
        (cols[1], t("after_dedup"), dataset["clean_rows"]),
        (cols[2], t("cancer_cases"), dataset["class_balance"].get("1", 0)),
        (cols[3], t("no_cancer_cases"), dataset["class_balance"].get("0", 0)),
    ]:
        column.markdown(
            f"<div class='kpi'><div class='lbl'>{title}</div>"
            f"<div class='val'>{value}</div></div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        "<div style=\"background:#1e2535;border:1px solid #2a3347;border-radius:10px;"
        "padding:14px 18px;margin:16px 0;font-size:.9rem\">"
        f"{t('key_finding')}</div>",
        unsafe_allow_html=True,
    )

    eda_left, eda_right = st.columns(2, gap="large")
    for column, name, title in [
        (eda_left, "eda_class.png", t("eda_class_title")),
        (eda_right, "eda_symptom_count.png", t("eda_symptom_title")),
    ]:
        if (ASSETS / name).exists():
            column.image(str(ASSETS / name), caption=title, width="stretch")

    st.markdown(f"**{t('encoded_dataset')}**")
    st.dataframe(
        pd.read_csv(ROOT / "survey_lung_cancer.csv").drop_duplicates(),
        width="stretch",
        height=320,
    )


def case_summary_html(case: dict) -> str:
    title, pct = decision_text(case["decision"], case["probability"], case["display"])
    colours = {"high": "#e63946", "low": "#00c9a7", "floor": "#00c9a7", "ood": "#f4a261"}
    colour = colours[case["decision"]]
    inp = case["inputs"]
    gender_txt = t("male") if inp["GENDER"] == 1 else t("female")
    factors = "".join(
        f"<span class='pill {'up' if v > 0 else 'down'}' style='margin:2px;display:inline-block'>"
        f"{feature_label(f)} {v:+.2f}</span>"
        for f, v in case["top"]
    )
    return (
        f"<div style='background:#161b25;border:1px solid {colour};border-radius:14px;padding:14px 16px'>"
        f"<div style='font-family:Nunito,Cairo,sans-serif;font-weight:800;font-size:1.1rem;color:{colour}'>{title}</div>"
        f"<div style='font-size:.95rem;font-weight:700;margin-top:4px'>{esc(inp.get('NAME') or t('unnamed'))}</div>"
        f"<div style='font-size:.85rem;margin:4px 0'>{pct} · {case['count']}/13 · {inp['AGE']} · {gender_txt}"
        f" · {t('smoking')}: {t('yes') if inp.get('SMOKING') else t('no')}</div>"
        f"<div style='margin-top:8px'>{factors}</div></div>"
    )


def demo_inputs() -> list[dict]:
    def blank(**overrides):
        base = {"GENDER": 0, "AGE": 30}
        for s in SYMPTOMS:
            base[s] = 0
        base.update(overrides)
        return base

    return [
        blank(GENDER=0, AGE=29),
        blank(GENDER=1, AGE=41, SMOKING=1, ANXIETY=1),
        blank(GENDER=0, AGE=58, SMOKING=1, COUGHING=1, FATIGUE=1, SHORTNESS_OF_BREATH=1,
              CHEST_PAIN=1, WHEEZING=1),
        blank(GENDER=1, AGE=67, SMOKING=1, YELLOW_FINGERS=1, CHRONIC_DISEASE=1, FATIGUE=1,
              WHEEZING=1, COUGHING=1, SHORTNESS_OF_BREATH=1, SWALLOWING_DIFFICULTY=1, CHEST_PAIN=1),
    ]


with tab_log:
    st.markdown(f"<div class='sec'>{t('log_title')}</div>", unsafe_allow_html=True)
    st.caption(t("log_caption"))
    ctl1, ctl2 = st.columns(2)
    if ctl1.button(t("load_demo"), key="load_demo"):
        for idx, item in enumerate(demo_inputs(), 1):
            item["NAME"] = f"{t('demo_patient')} {idx}"
            demo = compute_case(item)
            st.session_state.cases.append({
                "id": next_case_id(st.session_state.cases),
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S") + " (demo)",
                "inputs": item,
                "probability": demo["probability"],
                "display": demo["display"],
                "count": demo["count"],
                "decision": demo["decision"],
                "top": [(str(f), float(v)) for f, v in demo["contribution"].head(3).items()],
                "demo": True,
            })
        st.rerun()
    if ctl2.button(t("clear_log"), key="clear_log"):
        for case in st.session_state.cases:
            if not case.get("demo") and case.get("pdf_file"):
                delete_stored_file(SUBMISSIONS, case["pdf_file"])
        st.session_state.cases = []
        persist_cases([])
        st.rerun()

    cases = st.session_state.cases
    if not cases:
        st.info(t("empty_log"))
    else:
        rows = []
        for case in cases:
            rows.append({
                t("cases_col"): f"#{case['id']}",
                t("time_col"): case["time"],
                t("patient_name"): case["inputs"].get("NAME") or "—",
                t("col_age"): case["inputs"]["AGE"],
                t("col_gender"): t("male") if case["inputs"]["GENDER"] == 1 else t("female"),
                t("col_count"): case["count"],
                t("col_prob"): f"{case['display'] * 100:.1f}%",
                "Decision": decision_text(case["decision"], case["probability"], case["display"])[0],
            })
        st.dataframe(pd.DataFrame(rows).set_index(t("cases_col")), width="stretch")

        remove_options = {f"#{c['id']} · {c['time']}": idx for idx, c in enumerate(cases)}
        chosen = st.selectbox(t("remove_case"), list(remove_options), key="remove_choice")
        if st.button(t("remove_case"), key="do_remove"):
            removed = st.session_state.cases[remove_options[chosen]]
            if not removed.get("demo") and removed.get("pdf_file"):
                delete_stored_file(SUBMISSIONS, removed["pdf_file"])
            del st.session_state.cases[remove_options[chosen]]
            persist_cases(st.session_state.cases)
            st.rerun()

        labels = {
            f"#{c['id']} · {c['time']} · {decision_text(c['decision'], c['probability'], c['display'])[1]}": i
            for i, c in enumerate(cases)
        }
        st.markdown(f"<div class='sec'>{t('compare_title')}</div>", unsafe_allow_html=True)
        if len(cases) < 2:
            st.info(t("need_two"))
        else:
            sel_a, sel_b = st.columns(2)
            keys = list(labels)
            idx_a = sel_a.selectbox(t("choose_a"), keys, index=0, key="cmp_a")
            idx_b = sel_b.selectbox(t("choose_b"), keys, index=len(keys) - 1, key="cmp_b")
            col_a, col_b = st.columns(2, gap="large")
            col_a.markdown(case_summary_html(cases[labels[idx_a]]), unsafe_allow_html=True)
            col_b.markdown(case_summary_html(cases[labels[idx_b]]), unsafe_allow_html=True)

        st.markdown(f"<div class='sec'>{t('agg_title')}</div>", unsafe_allow_html=True)
        total = len(cases)
        high = sum(1 for c in cases if c["decision"] == "high")
        low = sum(1 for c in cases if c["decision"] in ("low", "floor"))
        ood = sum(1 for c in cases if c["decision"] == "ood")
        mean_risk = np.mean([c["display"] for c in cases]) * 100
        for column, title, value in zip(
            st.columns(5),
            [t("agg_total"), t("agg_mean"), t("agg_high"), t("agg_low"), t("agg_ood")],
            [total, f"{mean_risk:.1f}%", high, low, ood],
        ):
            column.markdown(
                f"<div class='kpi'><div class='lbl'>{title}</div>"
                f"<div class='val'>{value}</div></div>",
                unsafe_allow_html=True,
            )

        chart_left, chart_right = st.columns([3, 2], gap="large")
        with chart_left:
            fig = Figure(figsize=(6, 2.9))
            fig.patch.set_alpha(0)
            ax = fig.subplots()
            ax.set_facecolor("none")
            colours = [{"high": "#e63946", "ood": "#f4a261"}.get(c["decision"], "#00c9a7") for c in cases]
            ids = [f"#{c['id']}" for c in cases]
            ax.bar(ids, [c["display"] * 100 for c in cases], color=colours, width=0.65)
            ax.axhline(threshold_default * 100, ls="--", color="#6a7d96", lw=1)
            ax.set_ylim(0, 105)
            ax.set_ylabel("%", color="#6a7d96")
            ax.set_title(t("agg_chart"), color="#dce6f0", fontsize=10, fontweight="bold")
            ax.tick_params(colors="#6a7d96", labelsize=8)
            for spine in ax.spines.values():
                spine.set_color("#2a3347")
            ax.grid(axis="y", color="#2a3347", alpha=0.4)
            fig.tight_layout()
            st.pyplot(fig)
        with chart_right:
            counts = {s: 0 for s in SYMPTOMS}
            for case in cases:
                for s in SYMPTOMS:
                    counts[s] += int(case["inputs"].get(s, 0))
            top_symptoms = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:6]
            top_symptoms = [(s, n) for s, n in top_symptoms if n > 0]
            if top_symptoms:
                st.markdown(f"**{t('common_symptoms')}**")
                st.dataframe(
                    pd.DataFrame(
                        [{t("col_factors"): feature_label(s), t("agg_total"): n} for s, n in top_symptoms]
                    ).set_index(t("col_factors")),
                    width="stretch",
                )

with tab_fail:
    errors = metrics.get("error_analysis", {})
    st.markdown(f"<div class='sec'>{t('fail_title')}</div>", unsafe_allow_html=True)
    st.caption(t("fail_intro"))
    if errors:
        for column, title, value in zip(
            st.columns(4),
            [t("fail_kpi_errors"), t("fail_kpi_fn"), t("fail_kpi_fp"), t("fail_kpi_val")],
            [
                f"{errors['test_errors']} / {errors['test_total']}",
                errors["false_negatives"], errors["false_positives"],
                f"{errors['validation_errors']} / {errors['validation_total']}",
            ],
        ):
            column.markdown(
                f"<div class='kpi'><div class='lbl'>{title}</div>"
                f"<div class='val'>{value}</div></div>",
                unsafe_allow_html=True,
            )
        st.caption(t("threshold_used", thr=errors["threshold"]))

        st.markdown(f"<div class='sec'>{t('fail_table_title')}</div>", unsafe_allow_html=True)
        test_cases = errors.get("test_cases", [])
        if test_cases:
            table_rows = []
            for case in test_cases:
                factors = ", ".join(feature_label(s) for s in case["symptoms"]) or "—"
                table_rows.append({
                    t("col_type"): case["error_type"],
                    t("col_age"): case["age"],
                    t("col_gender"): t("male") if case["gender"] == "Male" else t("female"),
                    t("col_count"): case["symptom_count"],
                    t("col_factors"): factors,
                    t("col_true"): case["true_label"],
                    t("col_prob"): f"{case['probability'] * 100:.1f}%",
                    t("col_pred"): case["predicted"],
                })
            st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)
        else:
            st.success(t("fail_none"))
        if errors.get("false_negatives", 0) == 0:
            st.caption(t("fail_fn_none"))
        st.markdown(
            "<div style='background:#1e2535;border:1px solid #2a3347;border-radius:10px;"
            "padding:14px 18px;font-size:.9rem;margin:12px 0'>"
            f"{t('fail_insight')}</div>",
            unsafe_allow_html=True,
        )
    else:
        st.info(t("fail_none"))

    st.markdown(f"<div class='sec'>{t('blind_title')}</div>", unsafe_allow_html=True)
    for key in ("blind_1", "blind_2", "blind_3"):
        st.markdown(
            "<div style='background:#161b25;border:1px solid #2a3347;border-left:4px solid #f4a261;"
            "border-radius:10px;padding:12px 16px;margin-bottom:8px;font-size:.88rem'>"
            f"{t(key)}</div>",
            unsafe_allow_html=True,
        )
