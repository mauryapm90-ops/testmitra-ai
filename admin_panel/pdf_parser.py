"""TestMitra AI — Ultra-Clean Fast Question Parser (Zero-API • 100% Free • PDF / Excel / CSV)."""

from __future__ import annotations

import io
import re
from typing import Any
import xml.etree.ElementTree as ET
import zipfile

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

        raw_ans = _get_val(row, "correct_option", "correct_answer", "answer", "ans", "उत्तर", "correct_index")
        correct_index = -1
        raw_ans_upper = raw_ans.strip().upper()
        if raw_ans_upper in ("A", "1", "OPT_A", "OPTION A", "क"):
            correct_index = 0
        elif raw_ans_upper in ("B", "2", "OPT_B", "OPTION B", "ख"):
            correct_index = 1
        elif raw_ans_upper in ("C", "3", "OPT_C", "OPTION C", "ग"):
            correct_index = 2
        elif raw_ans_upper in ("D", "4", "OPT_D", "OPTION D", "घ"):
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
    b = block.strip()
    if not b:
        return None

    # 1. Answer Index Detection (Strict delimiter required like :, -, = to avoid matching 'उत्तर प्रदेश')
    ans_idx = -1
    ans_match = re.search(
        r"(?:^|\n|\s)(?:सही\s*उत्तर|उत्तर|Ans(?:wer)?|Correct\s*Option)\s*[:=\-\]\)]\s*[\(\[]?([A-Da-d1-4क-घ])[\)\]]?",
        b,
        re.IGNORECASE,
    )
    if ans_match:
        c = ans_match.group(1).upper()
        if c in "ABCD":
            ans_idx = ord(c) - ord("A")
        elif c in "कखगघ":
            ans_idx = "कखगघ".index(c)
        elif c in "1234":
            ans_idx = int(c) - 1

    # 2. Explanation Detection
    explanation = ""
    exp_match = re.search(
        r"(?:व्याख्या|Explanation|हल|Solution)\s*[:=\-\]\)]\s*(.*)",
        b,
        re.IGNORECASE | re.DOTALL,
    )
    if exp_match:
        explanation = exp_match.group(1).strip()

    # 3. Strip Answer & Explanation lines to isolate question and options
    content = b
    cut_match = re.search(
        r"(?:^|\n|\s)(?:(?:सही\s*उत्तर|Ans(?:wer)?|Correct\s*Option)\s*[:=\-\]\)]|उत्तर\s*[:=]\s*[\(\[]?[A-Da-d1-4क-घ]|उत्तर\s*-\s*[\(\[]?[A-Da-d1-4क-घ]|(?:व्याख्या|Explanation|हल|Solution)\s*[:=\-\]\)])",
        content,
        re.IGNORECASE,
    )
    if cut_match:
        content = content[: cut_match.start()].strip()

    # 4. Remove leading question numbering (e.g. '1. ', 'Q1. ', 'प्र. 1', 'प्र.1.')
    content = re.sub(
        r"^(?:Q(?:uestion)?\.?\s*\d+|\d{1,4}[\.\)]|प्र(?:श्न)?\.?\s*\d+[\.\)]?)[\s:\.\-]*",
        "",
        content,
    ).strip()

    # 5. Extract options: parenthesized or bracketed (A)/(B)/(C)/(D) or (1)/(2)/(3)/(4) or (क)/(ख)/(ग)/(घ)
    # Prefer options that start on newlines (avoids matching 'अभिकथन (A)' or '(A) और (R)' inside assertion-reason questions)
    nl_matches = list(re.finditer(r"(?:^|\n)\s*[\(\[]([A-Da-d1-4क-घ])[\)\]]\s*", content))
    nl_letters = [m.group(1).upper() for m in nl_matches]
    if nl_letters == ["A", "B", "C", "D"] or nl_letters[-4:] == ["A", "B", "C", "D"]:
        chosen_matches = nl_matches[-4:]
    else:
        opt_matches = list(re.finditer(r"[\(\[]([A-Da-d1-4क-घ])[\)\]]\s*", content))
        valid_combos = []
        for i_a, m_a in enumerate(opt_matches):
            if m_a.group(1).upper() == "A":
                for i_b in range(i_a + 1, len(opt_matches)):
                    if opt_matches[i_b].group(1).upper() == "B":
                        for i_c in range(i_b + 1, len(opt_matches)):
                            if opt_matches[i_c].group(1).upper() == "C":
                                for i_d in range(i_c + 1, len(opt_matches)):
                                    if opt_matches[i_d].group(1).upper() == "D":
                                        valid_combos.append([m_a, opt_matches[i_b], opt_matches[i_c], opt_matches[i_d]])
        if valid_combos:
            def score_combo(c):
                s = 0
                for m in c:
                    start = m.start()
                    if start == 0 or content[start - 1] == "\n":
                        s += 10
                    elif content[max(0, start - 2):start] == "\n ":
                        s += 10
                return s + c[0].start() * 0.001
            chosen_matches = max(valid_combos, key=score_combo)
        else:
            chosen_matches = []

    if len(chosen_matches) == 4:
        q_text = content[: chosen_matches[0].start()].strip()
        options: list[str] = []
        for i in range(4):
            start = chosen_matches[i].end()
            end = chosen_matches[i + 1].start() if i + 1 < 4 else len(content)
            clean_opt = re.sub(r"\s+", " ", content[start:end]).strip()
            options.append(clean_opt)
    else:
        # If no 4 options and no answer and no explanation, it is preamble/header text
        if ans_idx == -1 and not explanation:
            return None
        # Fallback line-by-line options
        lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
        if len(lines) >= 5:
            q_text = " ".join(lines[:-4]).strip()
            options = [re.sub(r"^[\(\[]?[A-Da-d1-4क-घ][\)\.\-\]]\s*", "", opt).strip() for opt in lines[-4:]]
        else:
            q_text = content
            options = ["Option A", "Option B", "Option C", "Option D"]

    # Format question text cleanly: preserve linebreaks for statements I/II, match lists, etc.
    q_lines = [ln.strip() for ln in q_text.splitlines() if ln.strip()]
    q_clean = "\n\n".join(q_lines).strip()
    q_clean = re.sub(r"^[\s\.\-\:\)]+", "", q_clean).strip()
    if not q_clean:
        return None

    # Format explanation cleanly: each numbered point on its own spaced line
    exp_lines = [ln.strip() for ln in explanation.splitlines() if ln.strip()]
    explanation_clean = "\n\n".join(exp_lines).strip()

    # Detect Hindi/English text
    has_hindi = bool(re.search(r"[\u0900-\u097F]", q_clean))
    q_hi = q_clean if has_hindi else ""
    q_en = q_clean if not has_hindi else ""

    return {
        "question_hi": q_hi or q_clean,
        "question_en": q_en or q_clean,
        "image_url": "",
        "options": options,
        "options_hi": options if has_hindi else [],
        "options_en": options if not has_hindi else [],
        "correct_index": ans_idx,
        "explanation": explanation_clean,
        "explanation_hi": explanation_clean if has_hindi else "",
        "explanation_en": explanation_clean if not has_hindi else "",
        "subject": "General",
    }


def merge_bilingual_questions(
    primary_qs: list[dict[str, Any]],
    secondary_qs: list[dict[str, Any]],
    secondary_lang: str = "en",
) -> tuple[list[dict[str, Any]], int]:
    """Merge a second language version (Q1->Q1, Q2->Q2) into already loaded questions."""
    merged_count = min(len(primary_qs), len(secondary_qs))
    for i in range(merged_count):
        p = primary_qs[i]
        s = secondary_qs[i]
        if secondary_lang == "en":
            p["question_en"] = s.get("question_en") or s.get("question_hi") or p.get("question_en", "")
            p["options_en"] = s.get("options_en") or s.get("options") or []
            p["explanation_en"] = s.get("explanation_en") or s.get("explanation") or ""
            if not p.get("options_hi"):
                p["options_hi"] = p.get("options", [])
            if not p.get("explanation_hi"):
                p["explanation_hi"] = p.get("explanation", "")
        else:
            p["question_hi"] = s.get("question_hi") or s.get("question_en") or p.get("question_hi", "")
            p["options_hi"] = s.get("options_hi") or s.get("options") or []
            p["explanation_hi"] = s.get("explanation_hi") or s.get("explanation") or ""
            if not p.get("options_en"):
                p["options_en"] = p.get("options", [])
            if not p.get("explanation_en"):
                p["explanation_en"] = p.get("explanation", "")

        if int(p.get("correct_index", -1)) == -1 and int(s.get("correct_index", -1)) != -1:
            p["correct_index"] = int(s["correct_index"])

    return primary_qs, merged_count


def parse_text_zero_api(raw_text: str) -> list[dict[str, Any]]:
    """Parse raw MCQ text (from TXT, DOCX, or direct copy-paste) into structured questions."""
    clean_text = raw_text.replace("\x00", "").strip()
    if not clean_text:
        return []

    # 1. Strip trailing ANSWER KEY / उत्तर कुंजी section so table rows don't get parsed as questions
    ans_key_cut = re.search(
        r"(?:^|\n|\r\n)\s*(?:ANSWER\s*KEY|उत्तर\s*कुंजी)",
        clean_text,
        re.IGNORECASE,
    )
    if ans_key_cut:
        clean_text = clean_text[: ans_key_cut.start()].strip()

    # 2. Smart split pattern: prioritize explicit question prefixes (प्र. or Q.) if present
    pra_count = len(re.findall(r"(?:^|\n|\r\n)\s*(?:प्र(?:श्न)?\.?\s*\d+|Q(?:uestion)?\.?\s*\d+)", clean_text))
    if pra_count >= 5:
        split_pattern = r"(?:^|\n|\r\n)\s*(?=(?:प्र(?:श्न)?\.?\s*\d+|Q(?:uestion)?\.?\s*\d+)[\.\)]?\s*)"
    else:
        split_pattern = r"(?:^|\n|\r\n)\s*(?=(?:Q(?:uestion)?\.?\s*\d+|\d{1,4}[\.\)]|प्र(?:श्न)?\.?\s*\d+)[\.\)]?\s+)"

    blocks = re.split(split_pattern, clean_text)

    extracted: list[dict[str, Any]] = []
    for b in blocks:
        parsed = parse_mcq_text_block(b)
        if parsed is not None:
            extracted.append(parsed)

    return extracted


def parse_docx_zero_api(docx_bytes: bytes) -> list[dict[str, Any]]:
    """Parse a Word (.docx) document exported from Google Docs/MS Word with 100% intact Hindi & formatting."""
    try:
        import docx
        doc = docx.Document(io.BytesIO(docx_bytes))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        return parse_text_zero_api("\n\n".join(paragraphs))
    except Exception:
        pass

    with zipfile.ZipFile(io.BytesIO(docx_bytes)) as zf:
        xml_bytes = zf.read("word/document.xml")

    root = ET.fromstring(xml_bytes)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paragraphs: list[str] = []
    for p in root.findall(".//w:p", ns):
        texts = []
        for child in p.iter():
            if child.tag.endswith("t") and child.text:
                texts.append(child.text)
            elif child.tag.endswith("br"):
                texts.append("\n")
        line = "".join(texts).strip()
        if line:
            paragraphs.append(line)

    return parse_text_zero_api("\n\n".join(paragraphs))


def parse_pdf_zero_api(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Parse a digital text PDF into structured questions with ZERO API KEY in ~0.05 seconds."""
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
            "Please upload a digital PDF, Word (.docx), Text (.txt), or Excel/CSV file."
        )

    return parse_text_zero_api(full_text)


def pdf_has_broken_hindi_glyphs(pdf_bytes: bytes) -> bool:
    """Return True if the PDF text layer contains null-byte glyph corruption (common in Google Docs Hindi PDFs)."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    for page in reader.pages[:3]:
        if "\x00" in (page.extract_text() or ""):
            return True
    return False
