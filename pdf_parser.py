"""TestMitra AI — Ultra-Clean Fast Question Parser (Zero-API • 100% Free • PDF / Excel / CSV)."""

from __future__ import annotations

import io
import re
from typing import Any

import pandas as pd
from pypdf import PdfReader


def get_sample_csv_template() -> str:
    """Return a clean, ready-to-use CSV template with bilingual support."""
    return (
        "question_hi,question_en,option_a,option_b,option_c,option_d,correct_option,explanation,subject,image_url\n"
        "भारत का राष्ट्रीय पशु कौन-सा है?,What is the national animal of India?,शेर (Lion),बाघ (Tiger),हाथी (Elephant),चीता (Cheetah),B,बाघ (पैंथरा टाइग्रिस) भारत का राष्ट्रीय पशु है।,सामान्य ज्ञान (GK),\n"
        "उत्तर प्रदेश की राजधानी क्या है?,What is the capital of Uttar Pradesh?,कानपुर (Kanpur),वाराणसी (Varanasi),लखनऊ (Lucknow),प्रयागराज (Prayagraj),C,लखनऊ उत्तर प्रदेश की प्रशासनिक राजधानी है।,UP Special,\n"
        "25 का वर्गमूल क्या है?,What is the square root of 25?,3,4,5,6,C,5 × 5 = 25,गणित (Math),\n"
    )


def parse_excel_csv_zero_api(file_bytes: bytes, filename: str) -> list[dict[str, Any]]:
    """Parse an Excel (.xlsx/.xls) or CSV spreadsheet into structured questions instantly with zero API."""
    buf = io.BytesIO(file_bytes)
    if filename.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(buf)
    else:
        df = pd.read_csv(buf)

    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    def _get_val(row: pd.Series, *candidates: str) -> str:
        for c in candidates:
            if c in row and pd.notna(row[c]):
                val = str(row[c]).strip()
                if val.lower() != "nan":
                    return val
        return ""

    questions: list[dict[str, Any]] = []

    for _, row in df.iterrows():
        q_hi = _get_val(row, "question_hi", "question_hindi", "question", "प्रश्न", "sawal")
        q_en = _get_val(row, "question_en", "question_english", "question_text", "question")

        if not q_hi and not q_en:
            continue

        opt_a = _get_val(row, "option_a", "option_1", "opt_a", "a", "विकल्प_a")
        opt_b = _get_val(row, "option_b", "option_2", "opt_b", "b", "विकल्प_b")
        opt_c = _get_val(row, "option_c", "option_3", "opt_c", "c", "विकल्प_c")
        opt_d = _get_val(row, "option_d", "option_4", "opt_d", "d", "विकल्प_d")
        options = [opt_a, opt_b, opt_c, opt_d]

        # Extract answer index
        raw_ans = _get_val(row, "correct_option", "correct_answer", "answer", "ans", "उत्तर", "correct_index")
        correct_index = -1
        raw_ans_upper = raw_ans.strip().upper()
        if raw_ans_upper in ("A", "1", "OPT_A", "OPTION A"):
            correct_index = 0
        elif raw_ans_upper in ("B", "2", "OPT_B", "OPTION B"):
            correct_index = 1
        elif raw_ans_upper in ("C", "3", "OPT_C", "OPTION C"):
            correct_index = 2
        elif raw_ans_upper in ("D", "4", "OPT_D", "OPTION D"):
            correct_index = 3

        explanation = _get_val(row, "explanation", "solution", "व्याख्या", "हल")
        subject = _get_val(row, "subject", "topic", "विषय", "category") or "General"
        image_url = _get_val(row, "image_url", "image", "diagram", "photo")

        questions.append({
            "question_hi": q_hi or q_en,
            "question_en": q_en or q_hi,
            "image_url": image_url,
            "options": options,
            "correct_index": correct_index,
            "explanation": explanation,
            "subject": subject,
        })

    return questions


def parse_mcq_text_block(block: str) -> dict[str, Any] | None:
    """Parse a single raw MCQ text block into structured dictionary with zero API."""
    block_clean = block.strip()
    if not block_clean:
        return None

    # 1. Answer Index Detection
    ans_idx = -1
    ans_match = re.search(
        r"(?:उत्तर|Ans(?:wer)?|Correct\s*Option)[\s:\.\-\]]*[\(\[]?([A-Ea-e1-5])[\)\]]?",
        block_clean,
        re.IGNORECASE,
    )
    if ans_match:
        ans_char = ans_match.group(1).upper()
        if ans_char in "ABCDE":
            ans_idx = ord(ans_char) - ord("A")
        elif ans_char in "12345":
            ans_idx = int(ans_char) - 1

    # 2. Explanation Detection
    explanation = ""
    exp_match = re.search(
        r"(?:व्याख्या|Explanation|हल|Solution)[\s:\.\-]*(.*)",
        block_clean,
        re.IGNORECASE | re.DOTALL,
    )
    if exp_match:
        explanation = exp_match.group(1).strip()

    # 3. Strip Answer & Explanation lines to isolate question and options
    main_part = block_clean
    for pat in [
        r"(?:उत्तर|Ans(?:wer)?|Correct\s*Option)[\s:\.\-\]]*[\(\[]?[A-Ea-e1-5][\)\]]?",
        r"(?:व्याख्या|Explanation|हल|Solution)[\s:\.\-]*",
    ]:
        m = re.search(pat, main_part, re.IGNORECASE)
        if m:
            main_part = main_part[: m.start()].strip()

    # 4. Extract Options (A, B, C, D)
    opt_matches = list(
        re.finditer(
            r"(?:^|\s|\n)(?:\(|\[)?([A-Da-d1-4])(?:\)|\.|\-|\])\s*",
            main_part,
        )
    )

    if len(opt_matches) >= 4:
        first_opt = opt_matches[0]
        q_text = main_part[: first_opt.start()].strip()
        options: list[str] = []
        for i in range(4):
            start = opt_matches[i].end()
            end = opt_matches[i + 1].start() if i + 1 < len(opt_matches) else len(main_part)
            options.append(main_part[start:end].strip())
    else:
        # Fallback line-by-line options
        lines = [ln.strip() for ln in main_part.splitlines() if ln.strip()]
        if len(lines) >= 5:
            q_text = " ".join(lines[:-4]).strip()
            options = [re.sub(r"^[\(\[]?[A-Da-d1-4][\)\.\-\]]\s*", "", opt).strip() for opt in lines[-4:]]
        else:
            q_text = main_part
            options = ["Option A", "Option B", "Option C", "Option D"]

    # Clean leading question numbers
    q_clean = re.sub(
        r"^(?:Q(?:uestion)?\.?\s*\d+|\b\d{1,4}[\.\)]|\bप्र(?:श्न)?\.?\s*\d+)[\s:\.\-]*",
        "",
        q_text,
    ).strip()

    if not q_clean:
        return None

    # Detect Hindi/English text
    has_hindi = bool(re.search(r"[\u0900-\u097F]", q_clean))
    q_hi = q_clean if has_hindi else ""
    q_en = q_clean if not has_hindi else ""

    return {
        "question_hi": q_hi or q_clean,
        "question_en": q_en or q_clean,
        "image_url": "",
        "options": options,
        "correct_index": ans_idx,
        "explanation": explanation,
        "subject": "General",
    }


def parse_pdf_zero_api(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Parse a digital text PDF into structured questions with ZERO API KEY in ~0.2 seconds."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    all_pages_text: list[str] = []
    for page in reader.pages:
        txt = page.extract_text() or ""
        if txt.strip():
            all_pages_text.append(txt)

    full_text = "\n".join(all_pages_text)
    if not full_text.strip():
        raise ValueError(
            "This PDF appears to be a scanned image without selectable text. "
            "Please upload a digital PDF or use the Excel/CSV template."
        )

    blocks = re.split(
        r"\n(?=(?:Q(?:uestion)?\.?\s*\d+|\b\d{1,4}[\.\)]|\bप्र(?:श्न)?\.?\s*\d+))",
        full_text,
    )

    extracted: list[dict[str, Any]] = []
    for b in blocks:
        parsed = parse_mcq_text_block(b)
        if parsed is not None:
            extracted.append(parsed)

    return extracted
