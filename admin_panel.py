"""TestMitra AI — Ultra-Clean Fast Admin Mission Control (1-Click Test Creator & Manager)."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv, set_key
import streamlit as st

import firebase_cloudinary
import pdf_parser

importlib.reload(firebase_cloudinary)
importlib.reload(pdf_parser)

from firebase_cloudinary import (
    delete_test_from_firestore,
    fetch_app_config,
    fetch_error_reports,
    fetch_published_tests,
    publish_test_to_firestore,
    reset_firebase_app,
    resolve_error_report,
    save_app_config,
    update_test_in_firestore,
    upload_image_to_cloudinary,
)
from pdf_parser import (
    get_sample_csv_template,
    merge_bilingual_questions,
    parse_docx_zero_api,
    parse_excel_csv_zero_api,
    parse_pdf_zero_api,
    parse_text_zero_api,
    pdf_has_broken_hindi_glyphs,
)

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
SERVICE_ACCOUNT_PATH = BASE_DIR / "serviceAccountKey.json"

# Auto-restore serviceAccountKey.json from Streamlit Cloud secrets if available
if not SERVICE_ACCOUNT_PATH.exists():
    try:
        if hasattr(st, "secrets") and "firebase_service_account" in st.secrets:
            SERVICE_ACCOUNT_PATH.write_text(
                json.dumps(dict(st.secrets["firebase_service_account"]), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
    except Exception:
        pass

load_dotenv(ENV_PATH)

st.set_page_config(
    page_title="TestMitra AI — Admin Panel",
    page_icon="📘",
    layout="wide",
)


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "extracted_questions": [],
        "last_test_doc": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _save_env_var(key: str, value: str) -> None:
    if not ENV_PATH.exists():
        ENV_PATH.touch()
    set_key(str(ENV_PATH), key, value)


def _get_env(name: str) -> str:
    import os
    val = os.getenv(name, "")
    if not val:
        try:
            if hasattr(st, "secrets"):
                val = st.secrets.get(name, "") or st.secrets.get(name.lower(), "")
        except Exception:
            pass
    return str(val) if val else ""


def _option_label(idx: int) -> str:
    return chr(65 + idx) if 0 <= idx < 26 else f"Opt{idx + 1}"


def _render_sidebar() -> dict[str, str]:
    with st.sidebar:
        st.title("📘 TestMitra AI")
        st.caption("Admin Panel • Fast Question Extraction & Test Publishing")
        st.divider()

        st.subheader("1. Firebase Firestore")
        has_secrets = False
        try:
            if hasattr(st, "secrets") and "firebase_service_account" in st.secrets:
                has_secrets = True
        except Exception:
            pass

        if has_secrets:
            st.success("🟢 Firebase Configured via Streamlit Secrets!")
        elif SERVICE_ACCOUNT_PATH.exists():
            st.success("🟢 serviceAccountKey.json Active")
            with st.expander("Update serviceAccountKey.json"):
                uploaded_sa = st.file_uploader("Upload new key", type=["json"], key="sa_replace")
                if uploaded_sa is not None:
                    SERVICE_ACCOUNT_PATH.write_bytes(uploaded_sa.getvalue())
                    reset_firebase_app()
                    st.success("Saved new key!")
                    st.rerun()
        else:
            st.warning("⚠️ serviceAccountKey.json Not Found")
            uploaded_sa = st.file_uploader("Upload serviceAccountKey.json", type=["json"], key="sa_upload")
            if uploaded_sa is not None:
                SERVICE_ACCOUNT_PATH.write_bytes(uploaded_sa.getvalue())
                reset_firebase_app()
                st.success("Saved serviceAccountKey.json!")
                st.rerun()

        st.divider()
        st.subheader("2. Cloudinary (Diagrams & Images)")
        cloud_name = st.text_input("Cloud Name", value=_get_env("CLOUDINARY_CLOUD_NAME"))
        upload_preset = st.text_input("Unsigned Upload Preset", value=_get_env("CLOUDINARY_UPLOAD_PRESET"))
        c_key = st.text_input("API Key (if signed)", value=_get_env("CLOUDINARY_API_KEY"), type="password")
        c_secret = st.text_input("API Secret (if signed)", value=_get_env("CLOUDINARY_API_SECRET"), type="password")
        if st.button("Save Cloudinary Settings", use_container_width=True):
            _save_env_var("CLOUDINARY_CLOUD_NAME", cloud_name)
            _save_env_var("CLOUDINARY_UPLOAD_PRESET", upload_preset)
            _save_env_var("CLOUDINARY_API_KEY", c_key)
            _save_env_var("CLOUDINARY_API_SECRET", c_secret)
            st.success("Saved to .env")

    return {
        "cloud_name": cloud_name,
        "upload_preset": upload_preset,
        "api_key": c_key,
        "api_secret": c_secret,
    }


def _render_question_editor(idx: int, q: dict[str, Any], cloudinary_cfg: dict[str, str]) -> None:
    with st.expander(f"Question #{idx + 1}: {q.get('question_hi') or q.get('question_en') or 'Question'}", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            q["question_hi"] = st.text_area("Question (Hindi)", value=q.get("question_hi", ""), key=f"q_hi_{idx}", height=80)
        with c2:
            q["question_en"] = st.text_area("Question (English)", value=q.get("question_en", ""), key=f"q_en_{idx}", height=80)

        # Image attachment
        cur_img = q.get("image_url", "")
        img_col1, img_col2 = st.columns([3, 1])
        with img_col1:
            q["image_url"] = st.text_input("Image / Diagram URL (Optional)", value=cur_img, key=f"q_img_{idx}")
        with img_col2:
            up_img = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg", "webp"], key=f"q_up_{idx}")
            if up_img is not None and st.button("Upload to Cloudinary", key=f"btn_up_{idx}"):
                try:
                    url = upload_image_to_cloudinary(
                        up_img.getvalue(),
                        up_img.name,
                        cloudinary_cfg.get("cloud_name", ""),
                        cloudinary_cfg.get("upload_preset", ""),
                        cloudinary_cfg.get("api_key", ""),
                        cloudinary_cfg.get("api_secret", ""),
                    )
                    q["image_url"] = url
                    st.success("Uploaded!")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Upload failed: {exc}")

        # Options (Primary / Hindi + Optional English)
        raw_opts = q.get("options_hi") or q.get("options", ["", "", "", ""])
        while len(raw_opts) < 4:
            raw_opts.append("")

        opt_cols = st.columns(4)
        updated_options: list[str] = []
        for o_idx in range(4):
            with opt_cols[o_idx]:
                val = st.text_input(
                    f"Option {_option_label(o_idx)} (HI)",
                    value=str(raw_opts[o_idx]),
                    key=f"q_{idx}_opt_{o_idx}",
                )
                updated_options.append(val)
        q["options"] = updated_options
        q["options_hi"] = updated_options

        raw_opts_en = q.get("options_en") or []
        if raw_opts_en:
            while len(raw_opts_en) < 4:
                raw_opts_en.append("")
            opt_en_cols = st.columns(4)
            updated_options_en: list[str] = []
            for o_idx in range(4):
                with opt_en_cols[o_idx]:
                    val_en = st.text_input(
                        f"Option {_option_label(o_idx)} (EN)",
                        value=str(raw_opts_en[o_idx]),
                        key=f"q_{idx}_opt_en_{o_idx}",
                    )
                    updated_options_en.append(val_en)
            q["options_en"] = updated_options_en

        # Correct answer & explanation
        ans_col1, ans_col2 = st.columns([1, 3])
        with ans_col1:
            cur_correct = int(q.get("correct_index", -1))
            if cur_correct not in (-1, 0, 1, 2, 3):
                cur_correct = -1
            q["correct_index"] = st.selectbox(
                "Correct Option",
                [-1, 0, 1, 2, 3],
                index=[-1, 0, 1, 2, 3].index(cur_correct),
                format_func=lambda x: "⚠️ Select Answer (-1)" if x == -1 else f"{_option_label(x)}: {updated_options[x][:30]}",
                key=f"q_ans_{idx}",
            )
        with ans_col2:
            exp_hi = st.text_input(
                "Explanation (Hindi)",
                value=q.get("explanation_hi") or q.get("explanation", ""),
                key=f"q_exp_{idx}",
            )
            q["explanation"] = exp_hi
            q["explanation_hi"] = exp_hi
            if q.get("explanation_en") or q.get("options_en"):
                q["explanation_en"] = st.text_input(
                    "Explanation (English)",
                    value=q.get("explanation_en", ""),
                    key=f"q_exp_en_{idx}",
                )

        q["subject"] = st.text_input("Subject / Topic", value=q.get("subject", "General"), key=f"q_subj_{idx}")


def _render_converter_tab(cloudinary_cfg: dict[str, str]) -> None:
    st.subheader("1. Test Configuration")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        category = st.selectbox("Category", ["UP Exams", "SSC", "Railways", "Banking", "Teaching", "Other"])
        exam_name = st.text_input("Exam Name", value="UPSSSC PET")
    with c2:
        title = st.text_input("Test Title", value="Full Mock Test 01")
        target_questions = st.number_input("Target Question Count", min_value=1, max_value=300, value=100)
    with c3:
        duration_mins = st.number_input("Paper Timer (mins)", min_value=5, max_value=300, value=120)
        positive_marks = st.number_input("Positive Marks", min_value=0.25, max_value=10.0, value=1.0, step=0.25)
    with c4:
        negative_marks = st.number_input("Negative Marks", min_value=0.0, max_value=5.0, value=0.25, step=0.05)
        is_free = st.checkbox("Free Mock Test", value=True)

    meta = {
        "category": category,
        "exam_name": exam_name,
        "title": title,
        "target_questions": target_questions,
        "duration_mins": duration_mins,
        "positive_marks": positive_marks,
        "negative_marks": negative_marks,
        "is_free": is_free,
    }

    st.divider()
    st.subheader("2. Fast Question Import (Zero-API • Instant • 100% Free)")
    st.info("💡 **शुद्ध हिंदी के लिए Tip:** Google Docs से **Word (.docx)** / **Text (.txt)** डाउनलोड करें या सीधे नीचे बॉक्स में **Copy-Paste** करें — 100% शुद्ध हिंदी बिना टूटे आएगी!")

    import_method = st.radio(
        "Import Method",
        ["📁 Upload File (Word .docx / Text .txt / Excel / CSV / PDF)", "📋 Direct Copy-Paste Text (Best for Google Docs Hindi)"],
        horizontal=True,
    )

    if "Upload File" in import_method:
        f1, f2 = st.columns([3, 1])
        with f1:
            uploaded_file = st.file_uploader(
                "Upload Word (.docx), Text (.txt), Excel/CSV, or Digital PDF",
                type=["docx", "txt", "pdf", "xlsx", "xls", "csv"],
            )
        with f2:
            st.markdown("**Sample Template**")
            sample_csv = get_sample_csv_template()
            st.download_button(
                "📥 Download CSV Template",
                data=sample_csv.encode("utf-8"),
                file_name="testmitra_sample_questions.csv",
                mime="text/csv",
                help="इस टेम्पलेट में सवाल भरकर अपलोड करें, 1 सेकंड में 100 सवाल टेस्ट तैयार हो जाएंगे!",
                use_container_width=True,
            )

        if st.button("⚡ Parse & Load Questions (Instant 0.05s)", type="primary", disabled=(uploaded_file is None)):
            try:
                fname = uploaded_file.name.lower()
                fbytes = uploaded_file.getvalue()
                if fname.endswith((".xlsx", ".xls", ".csv")):
                    extracted = parse_excel_csv_zero_api(fbytes, uploaded_file.name)
                    st.session_state["broken_hindi_pdf"] = False
                elif fname.endswith(".docx"):
                    extracted = parse_docx_zero_api(fbytes)
                    st.session_state["broken_hindi_pdf"] = False
                elif fname.endswith(".txt"):
                    extracted = parse_text_zero_api(fbytes.decode("utf-8", errors="ignore"))
                    st.session_state["broken_hindi_pdf"] = False
                else:
                    extracted = parse_pdf_zero_api(fbytes)
                    st.session_state["broken_hindi_pdf"] = pdf_has_broken_hindi_glyphs(fbytes)

                if not extracted:
                    st.warning("No questions could be extracted. Please check the file formatting or use Direct Copy-Paste.")
                else:
                    st.session_state["extracted_questions"] = extracted
                    st.success(f"✅ Instant Success! Extracted {len(extracted)} questions in 0.05 seconds!")
                    st.rerun()
            except Exception as exc:
                st.error(f"Extraction failed: {exc}")
                if "scanned image" in str(exc).lower():
                    st.warning("⚠️ **Scanned PDF Notice:** इस PDF में सेलेक्टेबल टेक्स्ट नहीं मिला (स्कैंड इमेज)। कृपया Google Docs से Word (.docx) डाउनलोड करें या Direct Copy-Paste का उपयोग करें!")
    else:
        pasted_text = st.text_area(
            "Paste Questions Directly Here (100% Pure Hindi Supported)",
            height=220,
            placeholder="1. उत्तर प्रदेश में गंगा नदी किस जिले से प्रवेश करती है? (A) सहारनपुर (B) बिजनौर (C) मुजफ्फरनगर (D) सोनभद्र\nउत्तर: (B) बिजनौर व्याख्या: गंगा नदी बिजनौर से प्रवेश करती है...",
        )
        if st.button("⚡ Parse Pasted Text (Instant 0.05s)", type="primary", disabled=not pasted_text.strip()):
            extracted = parse_text_zero_api(pasted_text)
            if not extracted:
                st.warning("No questions could be extracted. Make sure questions start with '1. ' and options have (A) (B) (C) (D).")
            else:
                st.session_state["extracted_questions"] = extracted
                st.success(f"✅ Instant Success! Extracted {len(extracted)} questions with 100% pure Hindi!")
                st.rerun()

    if st.session_state.get("broken_hindi_pdf"):
        st.error(
            "⚠️ **Google Docs PDF हिंदी मात्रा Warning:** आपकी अपलोड की गई PDF फ़ाइल के अंदर खुद Google Docs ने हिंदी की मात्राएँ (`ि`, `े`, `्र`) हटा दी हैं (जैसे `पदेश`, `म`, `कस`)। "
            "100% शुद्ध हिंदी के लिए कृपया **PDF की जगह Google Docs से Word (`.docx`) डाउनलोड करें या ऊपर '📋 Direct Copy-Paste Text' का उपयोग करें!**"
        )

    questions: list[dict[str, Any]] = st.session_state["extracted_questions"]

    st.divider()
    with st.expander("🌐 Step 2B: Add / Merge English Version (Testbook-Style Bilingual Switching)", expanded=True):
        st.caption("पहले ऊपर Step 2 में Hindi प्रश्न लोड करें, फिर यहाँ उन्हीं प्रश्नों का English वर्शन पेस्ट या अपलोड करें — Q1 से Q1 अपने आप मर्ज हो जाएगा!")
        if not questions:
            st.info("👆 पहले ऊपर Step 2 में Hindi सवाल Upload या Paste करके Parse करें, फिर यहाँ English वर्शन Merge करें।")
        merge_dir = st.radio(
            "Target Language to Merge",
            ["Merge English into Hindi questions (EN → HI)", "Merge Hindi into English questions (HI → EN)"],
            horizontal=True,
            key="merge_dir_radio",
        )
        sec_lang = "en" if "EN → HI" in merge_dir else "hi"
        m_file = st.file_uploader(
            "Upload Second Language File (Word .docx / Text .txt / PDF / CSV)",
            type=["docx", "txt", "pdf", "xlsx", "xls", "csv"],
            key="merge_file_uploader",
        )
        m_paste = st.text_area(
            "Or Paste Second Language Questions Directly Here",
            height=150,
            key="merge_paste_area",
            placeholder="1. Where does the Ganga river enter Uttar Pradesh? (A) Saharanpur (B) Bijnor (C) Muzaffarnagar (D) Sonbhadra\nAnswer: (B) Bijnor Explanation: ...",
        )
        if st.button("🔗 Merge Language Version (Q1 → Q1)", type="secondary", disabled=not questions):
            try:
                sec_qs: list[dict[str, Any]] = []
                if m_paste.strip():
                    sec_qs = parse_text_zero_api(m_paste)
                elif m_file is not None:
                    mfname = m_file.name.lower()
                    mfbytes = m_file.getvalue()
                    if mfname.endswith((".xlsx", ".xls", ".csv")):
                        sec_qs = parse_excel_csv_zero_api(mfbytes, m_file.name)
                    elif mfname.endswith(".docx"):
                        sec_qs = parse_docx_zero_api(mfbytes)
                    elif mfname.endswith(".txt"):
                        sec_qs = parse_text_zero_api(mfbytes.decode("utf-8", errors="ignore"))
                    else:
                        sec_qs = parse_pdf_zero_api(mfbytes)

                if not sec_qs:
                    st.warning("Could not parse any questions from the second language input.")
                else:
                    merged_qs, m_count = merge_bilingual_questions(questions, sec_qs, secondary_lang=sec_lang)
                    st.session_state["extracted_questions"] = merged_qs
                    st.success(f"✅ Testbook-Style Bilingual Ready! Merged {m_count} / {len(questions)} questions.")
                    st.rerun()
            except Exception as exc:
                st.error(f"Merge failed: {exc}")

    if not questions:
        st.info("Upload an Excel, CSV, Word (.docx), or Paste questions above to review, edit, and publish.")
        return

    st.divider()
    st.subheader("3. Question Review & Validation")

    extracted_count = len(questions)
    target_count = int(target_questions)
    missing_ans = sum(1 for q in questions if int(q.get("correct_index", -1)) == -1)

    m1, m2, m3 = st.columns(3)
    m1.metric("Extracted Questions", extracted_count)
    m2.metric("Target Questions", target_count)
    m3.metric("Missing Answers (-1)", missing_ans, delta=None if missing_ans == 0 else f"{missing_ans} missing")

    if extracted_count < target_count:
        st.warning(f"Count Notice: Extracted {extracted_count} questions, Target is {target_count}.")
    elif extracted_count > target_count:
        st.warning(f"Count Notice: Extracted {extracted_count} questions, Target is {target_count}.")
        if st.checkbox(f"Trim extra questions to first {target_count}", value=False):
            questions = questions[:target_count]
            st.session_state["extracted_questions"] = questions

    # Action bar
    act1, act2, act3 = st.columns([1, 1, 2])
    with act1:
        if st.button("➕ Add Blank Question"):
            questions.append({
                "question_hi": "",
                "question_en": "",
                "image_url": "",
                "options": ["", "", "", ""],
                "correct_index": -1,
                "explanation": "",
                "subject": "General",
            })
            st.session_state["extracted_questions"] = questions
            st.rerun()
    with act2:
        if st.button("🗑️ Clear All Questions"):
            st.session_state["extracted_questions"] = []
            st.rerun()

    # Question list preview
    for idx, q in enumerate(questions):
        _render_question_editor(idx, q, cloudinary_cfg)

    # Publish Section
    st.divider()
    st.subheader("4. Publish Test to Student App")

    if missing_ans > 0:
        st.error(f"⚠️ {missing_ans} questions are missing the correct answer. Please select correct options before publishing.")

    pub_disabled = len(questions) == 0 or missing_ans > 0
    if st.button("🚀 Publish Test to Firestore (Live in App)", type="primary", disabled=pub_disabled, use_container_width=True):
        try:
            # Build student app compatible test document
            clean_questions: list[dict[str, Any]] = []
            for i, q in enumerate(questions):
                opts_hi = q.get("options_hi") or q.get("options", ["", "", "", ""])
                opts_en = q.get("options_en") or []
                exp_hi = q.get("explanation_hi") or q.get("explanation", "")
                exp_en = q.get("explanation_en") or ""
                clean_questions.append({
                    "id": f"q_{i + 1}",
                    "question_hi": q.get("question_hi") or q.get("question_en") or "",
                    "question_en": q.get("question_en") or q.get("question_hi") or "",
                    "options": q.get("options", opts_hi),
                    "options_hi": opts_hi,
                    "options_en": opts_en,
                    "correct_index": int(q.get("correct_index", 0)),
                    "explanation": exp_hi or exp_en,
                    "explanation_hi": exp_hi,
                    "explanation_en": exp_en,
                    "subject": q.get("subject", "General"),
                    "image_url": q.get("image_url", ""),
                })

            now_iso = datetime.now(timezone.utc).isoformat()
            test_doc: dict[str, Any] = {
                "title": title,
                "exam_name": exam_name,
                "category": category,
                "target_questions": len(clean_questions),
                "total_questions": len(clean_questions),
                "duration_mins": int(duration_mins),
                "duration_minutes": int(duration_mins),
                "positive_marks": float(positive_marks),
                "negative_marks": float(negative_marks),
                "is_free": bool(is_free),
                "is_active": True,
                "status": "published",
                "questions": clean_questions,
                "created_at": now_iso,
                "updated_at": now_iso,
            }

            test_id = publish_test_to_firestore(SERVICE_ACCOUNT_PATH, test_doc)
            st.session_state["last_test_doc"] = test_doc
            st.success(f"🎉 Success! Test '{title}' published live with ID: `{test_id}` ({len(clean_questions)} questions).")
            st.balloons()
        except Exception as exc:
            st.error(f"Publish failed: {exc}")


def _render_manage_tests_tab() -> None:
    st.subheader("Manage Published Tests")
    try:
        tests = fetch_published_tests(SERVICE_ACCOUNT_PATH, limit=100)
    except Exception as exc:
        st.error(f"Could not load tests: {exc}")
        return

    if not tests:
        st.info("No published tests found in Firestore.")
        return

    st.caption(f"Total Published Tests: {len(tests)}")
    search = st.text_input("🔍 Search by Title or Exam Name", value="")
    filtered = [
        t for t in tests
        if search.lower() in str(t.get("title", "")).lower()
        or search.lower() in str(t.get("exam_name", "")).lower()
    ]

    for t in filtered:
        t_id = t["id"]
        q_count = len(t.get("questions", [])) or t.get("total_questions", 0)
        is_free = t.get("is_free", True)
        is_pinned = bool(t.get("is_pinned", False))
        duration = t.get("duration_minutes") or t.get("duration_mins", 120)

        pin_badge = "📌 PINNED • " if is_pinned else ""
        with st.expander(f"{pin_badge}📘 {t.get('title', 'Untitled')} • {t.get('exam_name', 'General')} ({q_count} Questions • {duration}m • {'FREE' if is_free else 'PAID'})"):
            col1, col2, col3 = st.columns([2, 1, 1])
            with col1:
                st.write(f"**Category:** {t.get('category', 'General')}")
                st.write(f"**Test ID:** `{t_id}`")
                st.write(f"**Created:** {t.get('created_at', 'N/A')}")
            with col2:
                new_free = st.checkbox("Free Test", value=is_free, key=f"free_{t_id}")
                if new_free != is_free:
                    update_test_in_firestore(SERVICE_ACCOUNT_PATH, t_id, {"is_free": new_free})
                    st.success("Updated!")
                    st.rerun()
                new_pinned = st.checkbox("📌 Pin to Top", value=is_pinned, key=f"pin_{t_id}")
                if new_pinned != is_pinned:
                    update_test_in_firestore(SERVICE_ACCOUNT_PATH, t_id, {"is_pinned": new_pinned})
                    st.success("Pin updated!")
                    st.rerun()
            with col3:
                if st.button("🗑️ Delete Test", key=f"del_{t_id}", type="secondary"):
                    delete_test_from_firestore(SERVICE_ACCOUNT_PATH, t_id)
                    st.success("Test deleted!")
                    st.rerun()


def _render_app_config_tab() -> None:
    st.subheader("Mega Mock & Mobile App Config")
    st.caption("Control live Sunday Mega Mock and Notice Banner on the student app homepage.")

    try:
        cfg = fetch_app_config(SERVICE_ACCOUNT_PATH)
    except Exception as exc:
        st.error(f"Failed to fetch config: {exc}")
        cfg = {}

    with st.form("app_config_form"):
        st.markdown("### 🔥 Sunday Mega Mock Test")
        active = st.checkbox("Mega Mock Active", value=bool(cfg.get("mega_mock_active", True)))
        title = st.text_input("Mega Mock Title", value=cfg.get("mega_mock_title", "All-UP Sunday Mega Mock 01"))
        exam = st.text_input("Exam Name", value=cfg.get("mega_mock_exam", "UPSSSC PET / UP Police"))
        date = st.text_input("Target Date", value=cfg.get("mega_mock_target_date", "Sunday, 9:00 AM"))
        part = st.number_input("Expected Participants", value=int(cfg.get("mega_mock_participants", 18400)))
        cutoff = st.number_input("Cutoff Marks", value=float(cfg.get("mega_mock_cutoff", 74.5)), step=0.5)
        test_id = st.text_input("Linked Test Document ID", value=cfg.get("mega_mock_test_id", ""))

        st.markdown("### 📢 Notice Ticker")
        notice_active = st.checkbox("Notice Active", value=bool(cfg.get("notice_active", True)))
        notice_text = st.text_input("Notice Text", value=cfg.get("notice_text", "All-UP Sunday Mega Mock Registration is Live!"))
        notice_tag = st.text_input("Notice Tag (e.g. NEW, LIVE)", value=cfg.get("notice_tag", "NEW"))

        if st.form_submit_button("💾 Save App Config", type="primary"):
            try:
                save_app_config(SERVICE_ACCOUNT_PATH, {
                    "mega_mock_active": active,
                    "mega_mock_title": title,
                    "mega_mock_exam": exam,
                    "mega_mock_target_date": date,
                    "mega_mock_participants": part,
                    "mega_mock_cutoff": cutoff,
                    "mega_mock_test_id": test_id,
                    "notice_active": notice_active,
                    "notice_text": notice_text,
                    "notice_tag": notice_tag,
                })
                st.success("App configuration updated successfully in Firestore!")
                st.rerun()
            except Exception as exc:
                st.error(f"Save failed: {exc}")

    st.divider()
    st.subheader("🗂️ Exam Categories Manager (Control Order & Top #1)")
    st.caption("यहाँ से तय करें कि Website और App पर कौन-सा Exam सबसे ऊपर (#1) दिखेगा और कौन-सी Categories दिखानी या जोड़नी हैं।")

    categories: list[dict[str, Any]] = list(cfg.get("exam_categories") or [
        {"name": "UPSSSC PET", "tag": "UPSSSC", "order": 1, "active": True},
        {"name": "UPPSC RO/ARO", "tag": "UPPSC", "order": 2, "active": True},
        {"name": "UP Police Constable/SI", "tag": "UP Police", "order": 3, "active": True},
        {"name": "UPTET / SuperTET", "tag": "Teaching", "order": 4, "active": True},
    ])
    categories.sort(key=lambda c: int(c.get("order", 99)))

    updated_cats: list[dict[str, Any]] = []
    for idx, cat in enumerate(categories):
        c1, c2, c3, c4, c5, c6 = st.columns([2.2, 1.5, 1.0, 0.9, 1.0, 0.8])
        with c1:
            c_name = st.text_input("Exam Name", value=str(cat.get("name", "")), key=f"cat_name_{idx}")
        with c2:
            c_tag = st.text_input("Short Tag / Chip", value=str(cat.get("tag", "")), key=f"cat_tag_{idx}")
        with c3:
            c_order = st.number_input("Order", min_value=1, max_value=99, value=int(cat.get("order", idx + 1)), key=f"cat_ord_{idx}")
        with c4:
            st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
            c_active = st.checkbox("Show", value=bool(cat.get("active", True)), key=f"cat_act_{idx}")
        with c5:
            st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
            if st.button("⬆️ Top #1", key=f"cat_top_{idx}"):
                reordered = []
                for j, item in enumerate(categories):
                    item_copy = dict(item)
                    item_copy["order"] = 1 if j == idx else (int(item.get("order", j + 1)) + 1)
                    reordered.append(item_copy)
                reordered.sort(key=lambda x: int(x["order"]))
                for k, item in enumerate(reordered):
                    item["order"] = k + 1
                save_app_config(SERVICE_ACCOUNT_PATH, {"exam_categories": reordered})
                st.success(f"'{c_name}' को #1 Top पर सेट कर दिया गया!")
                st.rerun()
        with c6:
            st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
            if st.button("🗑️", key=f"cat_del_{idx}", help="Delete category"):
                remaining = [dict(item) for j, item in enumerate(categories) if j != idx]
                save_app_config(SERVICE_ACCOUNT_PATH, {"exam_categories": remaining})
                st.success("Category removed!")
                st.rerun()

        updated_cats.append({
            "name": c_name.strip(),
            "tag": c_tag.strip() or c_name.strip(),
            "order": int(c_order),
            "active": bool(c_active),
        })

    if st.button("💾 Save All Categories & Order to Live App", type="primary"):
        try:
            updated_cats.sort(key=lambda x: int(x["order"]))
            save_app_config(SERVICE_ACCOUNT_PATH, {"exam_categories": updated_cats})
            st.success("✅ Exam Categories और Top Order लाइव Website & App में सेव हो गए!")
            st.rerun()
        except Exception as exc:
            st.error(f"Failed to save categories: {exc}")

    with st.form("add_exam_category_form"):
        st.markdown("#### ➕ Add New Exam Category")
        ac1, ac2, ac3 = st.columns([2, 1.5, 1])
        with ac1:
            new_name = st.text_input("New Exam Name (e.g. UP Lekhpal, SSC GD)")
        with ac2:
            new_tag = st.text_input("Short Tag (e.g. Lekhpal, SSC)")
        with ac3:
            new_order = st.number_input("Priority Order", min_value=1, max_value=99, value=len(categories) + 1)
        if st.form_submit_button("➕ Add & Save Category"):
            if not new_name.strip():
                st.warning("Please enter an Exam Name.")
            else:
                categories.append({
                    "name": new_name.strip(),
                    "tag": new_tag.strip() or new_name.strip(),
                    "order": int(new_order),
                    "active": True,
                })
                categories.sort(key=lambda x: int(x["order"]))
                save_app_config(SERVICE_ACCOUNT_PATH, {"exam_categories": categories})
                st.success(f"✅ Added '{new_name.strip()}' to live app!")
                st.rerun()


def _render_error_reports_tab() -> None:
    st.subheader("Student Error Reports")
    try:
        reports = fetch_error_reports(SERVICE_ACCOUNT_PATH, limit=100)
    except Exception as exc:
        st.error(f"Could not load error reports: {exc}")
        return

    if not reports:
        st.info("No student error reports found. All questions look good!")
        return

    st.caption(f"Total Reports: {len(reports)}")
    for r in reports:
        r_id = r["id"]
        status = r.get("status", "pending")
        status_badge = "🟢 Resolved" if status == "resolved" else "🔴 Pending"

        with st.expander(f"{status_badge} • Test: {r.get('test_title') or r.get('test_id')} (Q #{r.get('question_index', 0) + 1})"):
            st.write(f"**Reason:** {r.get('issue_type') or r.get('reason', 'N/A')}")
            st.write(f"**Student Comment:** {r.get('student_comment') or r.get('comment', 'No comment')}")
            st.write(f"**Reported At:** {r.get('created_at', 'N/A')}")
            if status != "resolved":
                note = st.text_input("Resolution Note", key=f"note_{r_id}")
                if st.button("Mark Resolved", key=f"res_{r_id}", type="primary"):
                    try:
                        resolve_error_report(SERVICE_ACCOUNT_PATH, r_id, admin_note=note)
                        st.success("Report marked resolved!")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Resolve failed: {exc}")


def main() -> None:
    _init_session_state()
    cloudinary_cfg = _render_sidebar()

    st.title("TestMitra AI — Admin Mission Control")
    tab1, tab2, tab3, tab4 = st.tabs([
        "📄 Upload & Convert Questions",
        "📚 Manage Published Tests",
        "🗓️ Mega Mock & App Config",
        "🚩 Student Error Reports",
    ])
    with tab1:
        _render_converter_tab(cloudinary_cfg)
    with tab2:
        _render_manage_tests_tab()
    with tab3:
        _render_app_config_tab()
    with tab4:
        _render_error_reports_tab()


if __name__ == "__main__":
    main()
