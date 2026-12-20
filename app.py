import copy
import csv
import html
import io
import json
import os
import random
import re
import time
from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from docx import Document
from dotenv import load_dotenv
from fpdf import FPDF
from groq import APIError, AuthenticationError, Groq, RateLimitError
from pypdf import PdfReader

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
APP_VERSION = "2.0"
MAX_SOURCE_CHARS = 14_000

# Free-tier text models on Groq (no credit card required)
FREE_MODELS: dict[str, dict[str, str]] = {
    "openai/gpt-oss-120b": {
        "label": "GPT-OSS 120B (Best quality)",
        "reasoning_effort": "low",
    },
    "openai/gpt-oss-20b": {
        "label": "GPT-OSS 20B (Fastest)",
        "reasoning_effort": "low",
    },
    "qwen/qwen3.8-27b": {
        "label": "Qwen 3.8 27B (Multimodal / no thinking mode)",
        "reasoning_effort": "none",
    },
}

QUESTION_TYPES: dict[str, str] = {
    "mcq": "Multiple Choice (4 options)",
    "true_false": "True / False",
    "fill_blank": "Fill in the Blank",
    "mixed": "Mixed (MCQ + True/False + Fill in the Blank)",
}

TYPE_BADGE_LABELS: dict[str, str] = {
    "mcq": "MCQ",
    "true_false": "True / False",
    "fill_blank": "Fill in Blank",
}

BLOOM_LEVELS: list[str] = [
    "Mixed",
    "Remember (Facts & Definitions)",
    "Understand (Concepts & Explanations)",
    "Apply (Real-World Scenarios)",
    "Analyze (Compare & Problem-Solve)",
]

LANGUAGES: list[str] = [
    "English",
    "Urdu",
    "Roman Urdu",
    "Arabic",
    "Hindi",
    "Spanish",
    "French",
    "German",
]

CUSTOM_CSS = """
<style>
.hero-box {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.16), rgba(16, 185, 129, 0.12));
    border: 1px solid rgba(99, 102, 241, 0.30);
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1.2rem;
}
.hero-title {
    font-size: 2rem;
    font-weight: 800;
    margin: 0 0 0.3rem 0;
    letter-spacing: -0.02em;
}
.hero-subtitle {
    margin: 0;
    opacity: 0.85;
    font-size: 1rem;
}
.badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-bottom: 0.55rem;
}
.badge {
    display: inline-block;
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    border: 1px solid rgba(148, 163, 184, 0.35);
    background: rgba(148, 163, 184, 0.12);
}
.badge-accent {
    border-color: rgba(99, 102, 241, 0.45);
    background: rgba(99, 102, 241, 0.15);
}
.badge-easy {
    border-color: rgba(16, 185, 129, 0.45);
    background: rgba(16, 185, 129, 0.14);
}
.badge-medium {
    border-color: rgba(245, 158, 11, 0.45);
    background: rgba(245, 158, 11, 0.14);
}
.badge-hard {
    border-color: rgba(239, 68, 68, 0.45);
    background: rgba(239, 68, 68, 0.14);
}
.flashcard {
    border: 1px solid rgba(99, 102, 241, 0.35);
    border-radius: 14px;
    padding: 1.4rem;
    background: rgba(99, 102, 241, 0.05);
    margin: 0.6rem 0 1rem 0;
}
.footer-note {
    text-align: center;
    opacity: 0.65;
    font-size: 0.82rem;
    padding: 1.2rem 0 0.5rem 0;
}
</style>
"""


# ---------------------------------------------------------------------------
# Environment & File Parsing Helpers
# ---------------------------------------------------------------------------
def get_api_key() -> str:
    """Resolve GROQ_API_KEY from environment/.env or Streamlit secrets."""
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("GROQ_API_KEY", "")).strip()
    except Exception:
        return ""


def extract_text_from_upload(uploaded_file: Any) -> tuple[str, str]:
    """Extract plain text from uploaded PDF, DOCX, TXT, or MD file."""
    filename = uploaded_file.name.lower()
    raw_bytes = uploaded_file.getvalue()

    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")

    if filename.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        text = "\n\n".join(p for p in pages if p)
        if not text:
            raise ValueError(
                "No readable text found in this PDF. It may be scanned/image-only."
            )
        return text, f"PDF ({len(reader.pages)} page{'s' if len(reader.pages) != 1 else ''})"

    if filename.endswith(".docx"):
        doc = Document(io.BytesIO(raw_bytes))
        parts: list[str] = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    parts.append(row_text)
        text = "\n".join(parts)
        if not text:
            raise ValueError("No readable text found in this DOCX file.")
        return text, "DOCX"

    if filename.endswith((".txt", ".md")):
        text = raw_bytes.decode("utf-8", errors="replace").strip()
        if not text:
            raise ValueError("Text file is empty.")
        return text, "Text/Markdown"

    raise ValueError("Unsupported file format. Please upload PDF, DOCX, TXT, or MD.")


def truncate_source_text(text: str, limit: int = MAX_SOURCE_CHARS) -> tuple[str, bool]:
    """Trim oversized source material safely while preserving whole words."""
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned, False
    cut = cleaned[:limit].rsplit(" ", 1)[0]
    return cut.strip(), True


# ---------------------------------------------------------------------------
# JSON Parsing, Validation & Shuffling
# ---------------------------------------------------------------------------
def parse_json_payload(raw_text: str) -> dict[str, Any]:
    """Parse JSON safely, stripping fences and surrounding chatter if present."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def parse_safe_int(value: Any) -> int | None:
    """Convert non-bool integer-like values safely."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def normalize_difficulty(value: str, fallback: str) -> str:
    val = str(value or "").strip().lower()
    if val in {"easy", "medium", "hard"}:
        return val.capitalize()
    return fallback if fallback in {"Easy", "Medium", "Hard"} else "Medium"


def validate_questions(
    payload: dict[str, Any],
    default_difficulty: str = "Medium",
    default_type: str = "mcq",
) -> list[dict[str, Any]]:
    """Validate and normalize MCQ, True/False, and Fill-in-the-Blank questions."""
    raw_questions = payload.get("questions")
    if not isinstance(raw_questions, list) or not raw_questions:
        raise ValueError("No questions found in the JSON payload.")

    validated: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_questions, start=1):
        if not isinstance(item, dict):
            continue

        question_text = str(item.get("question", "")).strip()
        if not question_text:
            continue

        q_type = str(item.get("type", default_type if default_type != "mixed" else "mcq")).strip().lower()
        if q_type not in {"mcq", "true_false", "fill_blank"}:
            q_type = "mcq"

        explanation = str(item.get("explanation", "")).strip() or "No explanation provided."
        hint = str(item.get("hint", "")).strip() or "Think carefully about the core concept."
        subtopic = str(item.get("subtopic", "")).strip() or "General"
        diff = normalize_difficulty(item.get("difficulty", ""), default_difficulty)

        if q_type == "mcq":
            options = item.get("options")
            ans_idx = parse_safe_int(item.get("answer_index"))
            if (
                not isinstance(options, list)
                or len(options) != 4
                or ans_idx is None
                or not (0 <= ans_idx < 4)
            ):
                raise ValueError(f"Question {idx} (MCQ) had an invalid format.")
            clean_options = [str(opt).strip() for opt in options]
            if any(not opt for opt in clean_options):
                raise ValueError(f"Question {idx} (MCQ) contained an empty option.")

            validated.append(
                {
                    "type": "mcq",
                    "question": question_text,
                    "options": clean_options,
                    "answer_index": ans_idx,
                    "correct_answer": clean_options[ans_idx],
                    "acceptable_answers": [],
                    "explanation": explanation,
                    "hint": hint,
                    "subtopic": subtopic,
                    "difficulty": diff,
                }
            )

        elif q_type == "true_false":
            ans_idx = parse_safe_int(item.get("answer_index"))
            if ans_idx is None:
                raw_ans = str(item.get("correct_answer", "")).strip().lower()
                if raw_ans in {"true", "t", "1"}:
                    ans_idx = 0
                elif raw_ans in {"false", "f", "0"}:
                    ans_idx = 1
            if ans_idx not in (0, 1):
                raise ValueError(f"Question {idx} (True/False) had an invalid answer.")

            options = ["True", "False"]
            validated.append(
                {
                    "type": "true_false",
                    "question": question_text,
                    "options": options,
                    "answer_index": ans_idx,
                    "correct_answer": options[ans_idx],
                    "acceptable_answers": [],
                    "explanation": explanation,
                    "hint": hint,
                    "subtopic": subtopic,
                    "difficulty": diff,
                }
            )

        else:  # fill_blank
            correct_answer = str(item.get("correct_answer", "")).strip()
            if not correct_answer:
                raise ValueError(f"Question {idx} (Fill in Blank) missed correct_answer.")
            raw_acceptable = item.get("acceptable_answers", [])
            acceptable: list[str] = []
            if isinstance(raw_acceptable, list):
                acceptable = [str(a).strip() for a in raw_acceptable if str(a).strip()]
            if correct_answer not in acceptable:
                acceptable.insert(0, correct_answer)

            validated.append(
                {
                    "type": "fill_blank",
                    "question": question_text,
                    "options": [],
                    "answer_index": None,
                    "correct_answer": correct_answer,
                    "acceptable_answers": acceptable,
                    "explanation": explanation,
                    "hint": hint,
                    "subtopic": subtopic,
                    "difficulty": diff,
                }
            )

    if not validated:
        raise ValueError("Model did not return any valid questions.")
    return validated


def shuffle_mcq_options(questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Randomly shuffle option order for MCQ questions while updating answer_index."""
    result: list[dict[str, Any]] = []
    for q in questions:
        item = copy.deepcopy(q)
        if item["type"] == "mcq":
            indexed = list(enumerate(item["options"]))
            random.shuffle(indexed)
            new_options: list[str] = []
            new_answer_idx = 0
            for new_pos, (orig_pos, text) in enumerate(indexed):
                new_options.append(text)
                if orig_pos == item["answer_index"]:
                    new_answer_idx = new_pos
            item["options"] = new_options
            item["answer_index"] = new_answer_idx
            item["correct_answer"] = new_options[new_answer_idx]
        result.append(item)
    return result


# ---------------------------------------------------------------------------
# Groq API Calls
# ---------------------------------------------------------------------------
def build_generation_prompt(
    source_text: str,
    num_questions: int,
    difficulty: str,
    question_type: str,
    bloom_level: str,
    language: str,
    focus_area: str,
) -> str:
    if question_type == "mcq":
        type_rules = '- Every question must have "type": "mcq" with exactly 4 distinct options (no "A)", "B)" prefixes) and integer "answer_index" (0-3).'
    elif question_type == "true_false":
        type_rules = '- Every question must have "type": "true_false", "options": ["True", "False"], and integer "answer_index" (0 for True, 1 for False).'
    elif question_type == "fill_blank":
        type_rules = '- Every question must have "type": "fill_blank", include "_____" in the question sentence, provide concise "correct_answer", and provide "acceptable_answers" (1-3 valid synonyms/variants).'
    else:
        type_rules = (
            '- Mix question types across the quiz using "mcq" (~50%), "true_false" (~25%), and "fill_blank" (~25%).\n'
            '- For "mcq": 4 distinct options (no A)/B) prefixes) and integer "answer_index" (0-3).\n'
            '- For "true_false": "options": ["True", "False"] and integer "answer_index" (0 for True, 1 for False).\n'
            '- For "fill_blank": include "_____" in the question, concise "correct_answer", and "acceptable_answers" list.'
        )

    difficulty_rule = (
        "Progress smoothly from Easy to Medium to Hard across the quiz."
        if difficulty == "Adaptive Mix"
        else f'Target "{difficulty}" difficulty overall.'
    )

    bloom_rule = (
        "Mix cognitive levels (Remember, Understand, Apply, Analyze)."
        if bloom_level == "Mixed"
        else f"Focus primarily on the Bloom's Taxonomy level: {bloom_level}."
    )

    focus_line = f"\nExtra focus / instructions from user: {focus_area.strip()}" if focus_area.strip() else ""

    return f"""You are an expert educator and assessment designer.
Create exactly {num_questions} high-quality quiz questions strictly grounded in the topic or study material below.

Requirements:
- Language: Write all questions, options, hints, subtopics, and explanations in {language}. (Keep JSON keys and type labels strictly in English; keep True/False options as "True" and "False".)
- Difficulty: {difficulty_rule}
- Cognitive level: {bloom_rule}
{type_rules}
- Add a concise 1-sentence "hint" that nudges thinking WITHOUT giving away the answer directly.
- Add a concise 1-2 sentence "explanation" justifying the correct answer.
- Add a short "subtopic" (2-4 words) categorizing the exact concept tested.
- Add "difficulty" as one of: "Easy", "Medium", "Hard".
- Avoid trick ambiguity, repeated questions, or trivial filler.{focus_line}

Return ONLY a valid JSON object matching this schema:
{{
  "questions": [
    {{
      "type": "mcq",
      "question": "Question text?",
      "options": ["Option 1", "Option 2", "Option 3", "Option 4"],
      "answer_index": 0,
      "explanation": "Why this option is right.",
      "hint": "Helpful nudge without revealing the answer.",
      "subtopic": "Core Concept",
      "difficulty": "Medium"
    }},
    {{
      "type": "true_false",
      "question": "Statement to evaluate.",
      "options": ["True", "False"],
      "answer_index": 1,
      "explanation": "Why this statement is false.",
      "hint": "Re-read the key condition in the statement.",
      "subtopic": "Key Rule",
      "difficulty": "Easy"
    }},
    {{
      "type": "fill_blank",
      "question": "The process by which plants convert light into energy is _____.",
      "correct_answer": "photosynthesis",
      "acceptable_answers": ["photosynthesis"],
      "explanation": "Plants use sunlight, water, and CO2 in photosynthesis.",
      "hint": "Starts with 'photo'.",
      "subtopic": "Plant Biology",
      "difficulty": "Easy"
    }}
  ]
}}

Topic / Study Material:
\"\"\"{source_text}\"\"\""""


def generate_quiz(
    api_key: str,
    model_id: str,
    source_text: str,
    num_questions: int,
    difficulty: str,
    question_type: str,
    bloom_level: str,
    language: str,
    focus_area: str,
    shuffle_options: bool,
) -> list[dict[str, Any]]:
    client = Groq(api_key=api_key)
    reasoning_effort = FREE_MODELS[model_id]["reasoning_effort"]
    max_tokens = min(8192, max(3000, num_questions * 550))

    prompt = build_generation_prompt(
        source_text=source_text,
        num_questions=num_questions,
        difficulty=difficulty,
        question_type=question_type,
        bloom_level=bloom_level,
        language=language,
        focus_area=focus_area,
    )

    completion = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.6,
        max_completion_tokens=max_tokens,
        response_format={"type": "json_object"},
        reasoning_format="hidden",
        reasoning_effort=reasoning_effort,
    )

    content = completion.choices[0].message.content or ""
    payload = parse_json_payload(content)
    questions = validate_questions(
        payload,
        default_difficulty="Medium" if difficulty == "Adaptive Mix" else difficulty,
        default_type=question_type,
    )
    if shuffle_options:
        questions = shuffle_mcq_options(questions)
    return questions


def generate_study_plan(
    api_key: str,
    model_id: str,
    topic: str,
    language: str,
    missed_items: list[dict[str, Any]],
) -> str:
    """Generate a personalized study plan targeting weak concepts."""
    client = Groq(api_key=api_key)
    reasoning_effort = FREE_MODELS[model_id]["reasoning_effort"]

    summary_lines = []
    for i, item in enumerate(missed_items[:12], start=1):
        q = item["question"]
        summary_lines.append(
            f"{i}. [Subtopic: {q['subtopic']}] Question: {q['question']} | "
            f"Student answered: {item['user_display']} | Correct answer: {q['correct_answer']}"
        )

    prompt = f"""You are a supportive, concise AI tutor.
Based on the quiz mistakes below for topic "{topic}", write a focused study plan in {language}.

Include:
1. **Weak Concepts Summary** (short bullet points highlighting patterns in mistakes)
2. **Quick Concept Refresh** (brief, crystal-clear explanations of the missed ideas)
3. **3-Step Mini Study Plan** (actionable steps to master these weak areas fast)
4. **Common Traps to Avoid**

Mistakes:
{chr(10).join(summary_lines)}"""

    completion = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.5,
        max_completion_tokens=2048,
        reasoning_format="hidden",
        reasoning_effort=reasoning_effort,
    )
    return (completion.choices[0].message.content or "").strip()


# ---------------------------------------------------------------------------
# Grading & Analytics Helpers
# ---------------------------------------------------------------------------
def normalize_text_answer(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "").strip().lower())
    return cleaned.strip(".,;:!?\"'`")


def is_answer_correct(question: dict[str, Any], user_val: Any) -> bool:
    if user_val is None or user_val == "":
        return False
    if question["type"] in {"mcq", "true_false"}:
        return user_val == question["answer_index"]
    norm_user = normalize_text_answer(str(user_val))
    if not norm_user:
        return False
    valid_set = {normalize_text_answer(question["correct_answer"])}
    valid_set.update(normalize_text_answer(a) for a in question.get("acceptable_answers", []))
    return norm_user in valid_set


def format_user_answer(question: dict[str, Any], user_val: Any) -> str:
    if user_val is None or user_val == "":
        return "Unanswered"
    if question["type"] in {"mcq", "true_false"}:
        if isinstance(user_val, int) and 0 <= user_val < len(question["options"]):
            return question["options"][user_val]
        return "Unanswered"
    return str(user_val).strip() or "Unanswered"


def compute_grade(pct: float) -> str:
    if pct >= 90:
        return "A+"
    if pct >= 80:
        return "A"
    if pct >= 70:
        return "B"
    if pct >= 60:
        return "C"
    if pct >= 50:
        return "D"
    return "F"


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    total = max(0, int(seconds))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def evaluate_quiz(
    quiz: list[dict[str, Any]],
    answers: dict[int, Any],
) -> tuple[int, float, list[dict[str, Any]]]:
    score = 0
    results: list[dict[str, Any]] = []
    for idx, q in enumerate(quiz):
        raw_ans = answers.get(idx)
        correct = is_answer_correct(q, raw_ans)
        if correct:
            score += 1
        results.append(
            {
                "idx": idx,
                "question": q,
                "raw_answer": raw_ans,
                "user_display": format_user_answer(q, raw_ans),
                "correct": correct,
            }
        )
    pct = (score / len(quiz)) * 100.0 if quiz else 0.0
    return score, pct, results


# ---------------------------------------------------------------------------
# Export Generators (JSON, Markdown, CSV, Printable HTML, PDF)
# ---------------------------------------------------------------------------
def build_markdown_export(
    quiz: list[dict[str, Any]],
    meta: dict[str, Any],
    include_answers: bool = True,
) -> str:
    lines = [
        f"# {meta.get('topic', 'AI Quiz')}",
        "",
        f"- **Questions:** {len(quiz)}",
        f"- **Difficulty:** {meta.get('difficulty', 'Medium')}",
        f"- **Language:** {meta.get('language', 'English')}",
        f"- **Generated:** {meta.get('created_at', '')}",
        "",
        "---",
        "",
    ]
    for idx, q in enumerate(quiz, start=1):
        badge = TYPE_BADGE_LABELS.get(q["type"], q["type"])
        lines.append(f"### Q{idx}. {q['question']}")
        lines.append(f"*{badge} | {q['difficulty']} | {q['subtopic']}*")
        lines.append("")
        if q["type"] in {"mcq", "true_false"}:
            for opt_i, opt in enumerate(q["options"]):
                lines.append(f"- {chr(65 + opt_i)}) {opt}")
        else:
            lines.append("- Answer: ______________________")
        lines.append("")
        if include_answers:
            lines.append(f"> **Answer:** {q['correct_answer']}  ")
            lines.append(f"> **Explanation:** {q['explanation']}")
            lines.append("")
    return "\n".join(lines)


def build_csv_bytes(
    quiz: list[dict[str, Any]],
    answers: dict[int, Any] | None = None,
) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    headers = [
        "#",
        "Type",
        "Difficulty",
        "Subtopic",
        "Question",
        "Option A",
        "Option B",
        "Option C",
        "Option D",
        "Correct Answer",
        "Hint",
        "Explanation",
    ]
    if answers is not None:
        headers.extend(["Your Answer", "Result"])
    writer.writerow(headers)

    def safe_cell(val: Any) -> str:
        s = str(val or "")
        if s and s[0] in ("=", "+", "-", "@"):
            try:
                float(s)
                return s
            except ValueError:
                return "'" + s
        return s

    for idx, q in enumerate(quiz, start=1):
        opts = q["options"] + [""] * (4 - len(q["options"]))
        row = [
            idx,
            TYPE_BADGE_LABELS.get(q["type"], q["type"]),
            q["difficulty"],
            safe_cell(q["subtopic"]),
            safe_cell(q["question"]),
            safe_cell(opts[0]),
            safe_cell(opts[1]),
            safe_cell(opts[2]),
            safe_cell(opts[3]),
            safe_cell(q["correct_answer"]),
            safe_cell(q["hint"]),
            safe_cell(q["explanation"]),
        ]
        if answers is not None:
            raw_ans = answers.get(idx - 1)
            row.append(safe_cell(format_user_answer(q, raw_ans)))
            row.append("Correct" if is_answer_correct(q, raw_ans) else "Incorrect")
        writer.writerow(row)

    return buffer.getvalue().encode("utf-8-sig")


def build_html_export(
    quiz: list[dict[str, Any]],
    meta: dict[str, Any],
    include_answers: bool = True,
) -> bytes:
    """Create a print-ready HTML sheet (supports Unicode & RTL scripts like Urdu/Arabic)."""
    title = html.escape(meta.get("topic", "AI Generated Quiz"))
    cards: list[str] = []
    for idx, q in enumerate(quiz, start=1):
        q_html = html.escape(q["question"])
        badge = html.escape(f"{TYPE_BADGE_LABELS.get(q['type'], q['type'])} • {q['difficulty']} • {q['subtopic']}")
        if q["type"] in {"mcq", "true_false"}:
            opt_items = "".join(
                f"<li><strong>{chr(65 + i)})</strong> {html.escape(opt)}</li>"
                for i, opt in enumerate(q["options"])
            )
            body = f"<ul class='opts'>{opt_items}</ul>"
        else:
            body = "<p class='blank-line'>Answer: _____________________________________</p>"

        ans_block = ""
        if include_answers:
            ans_block = (
                f"<div class='ans' dir='auto'><strong>Answer:</strong> {html.escape(q['correct_answer'])}"
                f"<br><em>Explanation:</em> {html.escape(q['explanation'])}</div>"
            )

        cards.append(
            f"<section class='q-card'>"
            f"<div class='q-meta'>{badge}</div>"
            f"<h3 dir='auto'>Q{idx}. {q_html}</h3>"
            f"{body}"
            f"{ans_block}"
            f"</section>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>{title}</title>
<style>
  body {{ font-family: system-ui, -apple-system, 'Segoe UI', Tahoma, sans-serif; max-width: 820px; margin: 24px auto; padding: 0 20px; color: #1e293b; line-height: 1.5; }}
  header {{ border-bottom: 2px solid #6366f1; padding-bottom: 12px; margin-bottom: 20px; }}
  h1 {{ margin: 0 0 6px; font-size: 24px; color: #312e81; }}
  .sub {{ font-size: 13px; color: #64748b; }}
  .q-card {{ border: 1px solid #cbd5e1; border-radius: 10px; padding: 14px 16px; margin-bottom: 14px; page-break-inside: avoid; }}
  .q-meta {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: #6366f1; font-weight: 700; margin-bottom: 4px; }}
  h3 {{ margin: 0 0 8px; font-size: 16px; }}
  .opts {{ list-style: none; padding-left: 0; margin: 6px 0; }}
  .opts li {{ padding: 3px 0; }}
  .blank-line {{ margin: 12px 0 4px; }}
  .ans {{ margin-top: 10px; padding: 8px 10px; background: #f1f5f9; border-left: 3px solid #10b981; border-radius: 4px; font-size: 13px; }}
  @media print {{ .no-print {{ display: none; }} body {{ margin: 10px auto; }} }}
</style>
</head>
<body>
<button class="no-print" onclick="window.print()" style="margin-bottom:16px;padding:8px 14px;background:#6366f1;color:white;border:none;border-radius:6px;cursor:pointer;">Print / Save as PDF</button>
<header>
  <h1 dir="auto">{title}</h1>
  <div class="sub">{len(quiz)} Questions &bull; {html.escape(meta.get('difficulty', 'Medium'))} &bull; {html.escape(meta.get('language', 'English'))} &bull; Generated {html.escape(meta.get('created_at', ''))}</div>
</header>
{"".join(cards)}
</body>
</html>"""
    return doc.encode("utf-8")


def sanitize_for_latin1(text: str) -> str:
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
        "\u2022": "*",
        "\u00a0": " ",
        "\u2212": "-",
        "\u00d7": "x",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text


def build_pdf_bytes(
    quiz: list[dict[str, Any]],
    meta: dict[str, Any],
    include_answers: bool = True,
) -> bytes | None:
    """Build a clean PDF using Helvetica (returns None if non-Latin script is detected)."""
    all_text_parts = [meta.get("topic", "AI Quiz")]
    for q in quiz:
        all_text_parts.extend([q["question"], q["correct_answer"], q["explanation"], q["subtopic"], *q["options"]])
    combined = sanitize_for_latin1(" ".join(all_text_parts))
    try:
        combined.encode("latin-1")
    except UnicodeEncodeError:
        return None

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 18)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(pdf.epw, 10, sanitize_for_latin1(meta.get("topic", "AI Generated Quiz")))

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(100, 116, 139)
    subtitle = (
        f"{len(quiz)} Questions | Difficulty: {meta.get('difficulty', 'Medium')} | "
        f"Language: {meta.get('language', 'English')} | {meta.get('created_at', '')}"
    )
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(pdf.epw, 6, sanitize_for_latin1(subtitle))
    pdf.ln(3)
    pdf.set_text_color(15, 23, 42)

    for idx, q in enumerate(quiz, start=1):
        pdf.set_font("Helvetica", "B", 11)
        q_line = f"Q{idx}. {sanitize_for_latin1(q['question'])}"
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 6, q_line)

        pdf.set_font("Helvetica", "I", 9)
        pdf.set_text_color(99, 102, 241)
        meta_line = f"[{TYPE_BADGE_LABELS.get(q['type'], q['type'])} | {q['difficulty']} | {sanitize_for_latin1(q['subtopic'])}]"
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 5, meta_line)
        pdf.set_text_color(15, 23, 42)

        pdf.set_font("Helvetica", "", 10)
        if q["type"] in {"mcq", "true_false"}:
            for opt_i, opt in enumerate(q["options"]):
                pdf.set_x(pdf.l_margin + 4)
                pdf.multi_cell(pdf.epw - 4, 5.5, f"{chr(65 + opt_i)}) {sanitize_for_latin1(opt)}")
        else:
            pdf.set_x(pdf.l_margin + 4)
            pdf.multi_cell(pdf.epw - 4, 6, "Answer: ___________________________________")

        if include_answers:
            pdf.ln(1)
            pdf.set_font("Helvetica", "B", 9)
            pdf.set_text_color(16, 120, 80)
            pdf.set_x(pdf.l_margin + 4)
            pdf.multi_cell(pdf.epw - 4, 5, f"Answer: {sanitize_for_latin1(q['correct_answer'])}")
            pdf.set_font("Helvetica", "", 9)
            pdf.set_text_color(71, 85, 105)
            pdf.set_x(pdf.l_margin + 4)
            pdf.multi_cell(pdf.epw - 4, 5, f"Explanation: {sanitize_for_latin1(q['explanation'])}")
            pdf.set_text_color(15, 23, 42)
        pdf.ln(4)

    return bytes(pdf.output())


# ---------------------------------------------------------------------------
# UI Helpers
# ---------------------------------------------------------------------------
def render_badges(question: dict[str, Any]) -> None:
    diff = question.get("difficulty", "Medium")
    diff_cls = {
        "Easy": "badge-easy",
        "Medium": "badge-medium",
        "Hard": "badge-hard",
    }.get(diff, "badge-medium")
    type_label = html.escape(TYPE_BADGE_LABELS.get(question["type"], question["type"]))
    subtopic = html.escape(question.get("subtopic", "General"))
    st.markdown(
        f"""<div class="badge-row">
            <span class="badge badge-accent">{type_label}</span>
            <span class="badge {diff_cls}">{html.escape(diff)}</span>
            <span class="badge">{subtopic}</span>
        </div>""",
        unsafe_allow_html=True,
    )


def render_live_timer(time_limit_min: int, start_time: float) -> None:
    """Pure client-side live countdown timer (zero server reruns)."""
    remaining = max(0, int(time_limit_min * 60 - (time.time() - start_time)))
    timer_html = f"""
    <div id="quiz-timer" style="
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 15px;
        font-weight: 700;
        padding: 8px 14px;
        border-radius: 10px;
        border: 1px solid rgba(99, 102, 241, 0.45);
        background: rgba(99, 102, 241, 0.12);
        color: #6366f1;
        display: inline-flex;
        align-items: center;
        gap: 8px;
    ">
      <span>Time Remaining:</span>
      <span id="time-display">--:--</span>
    </div>
    <script>
      (function() {{
        let sec = {remaining};
        const el = document.getElementById("time-display");
        const box = document.getElementById("quiz-timer");
        function tick() {{
          const m = Math.floor(sec / 60);
          const s = sec % 60;
          el.textContent = String(m).padStart(2, "0") + ":" + String(s).padStart(2, "0");
          if (sec <= 60 && sec > 0) {{
            box.style.borderColor = "rgba(245, 158, 11, 0.7)";
            box.style.background = "rgba(245, 158, 11, 0.16)";
            box.style.color = "#d97706";
          }} else if (sec <= 0) {{
            el.textContent = "00:00 (Time Up!)";
            box.style.borderColor = "rgba(239, 68, 68, 0.7)";
            box.style.background = "rgba(239, 68, 68, 0.16)";
            box.style.color = "#dc2626";
            return;
          }}
          sec -= 1;
          setTimeout(tick, 1000);
        }}
        tick();
      }})();
    </script>
    """
    components.html(timer_html, height=48)


def init_state() -> None:
    defaults: dict[str, Any] = {
        "quiz": [],
        "quiz_meta": {},
        "quiz_version": 0,
        "quiz_start_time": None,
        "elapsed_seconds": None,
        "submitted": False,
        "user_answers": {},
        "practice_index": 0,
        "practice_checked": {},
        "practice_answers": {},
        "practice_hints": {},
        "flashcard_revealed": {},
        "flashcard_status": {},
        "study_plan": "",
        "history": [],
        "last_saved_version": -1,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def activate_new_quiz(questions: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    st.session_state.quiz = questions
    st.session_state.quiz_meta = meta
    st.session_state.quiz_version += 1
    st.session_state.quiz_start_time = time.time()
    st.session_state.elapsed_seconds = None
    st.session_state.submitted = False
    st.session_state.user_answers = {}
    st.session_state.practice_index = 0
    st.session_state.practice_checked = {}
    st.session_state.practice_answers = {}
    st.session_state.practice_hints = {}
    st.session_state.flashcard_revealed = {}
    st.session_state.flashcard_status = {}
    st.session_state.study_plan = ""


def record_history_once(score: int, pct: float, total: int, elapsed: float | None) -> None:
    ver = st.session_state.quiz_version
    if st.session_state.last_saved_version == ver:
        return
    meta = st.session_state.quiz_meta
    st.session_state.history.insert(
        0,
        {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "topic": meta.get("topic", "Untitled Quiz"),
            "model": meta.get("model_label", meta.get("model_id", "")),
            "difficulty": meta.get("difficulty", "Medium"),
            "score": score,
            "total": total,
            "pct": round(pct, 1),
            "grade": compute_grade(pct),
            "elapsed": format_duration(elapsed),
            "quiz": copy.deepcopy(st.session_state.quiz),
            "meta": copy.deepcopy(meta),
        },
    )
    st.session_state.history = st.session_state.history[:20]
    st.session_state.last_saved_version = ver


# ---------------------------------------------------------------------------
# View Sections
# ---------------------------------------------------------------------------
def render_export_center(quiz: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    with st.expander("Export Center (PDF, Printable HTML, Markdown, CSV, JSON)", expanded=False):
        include_answers = st.checkbox(
            "Include answers & explanations in PDF / HTML / Markdown exports",
            value=True,
            key=f"exp_inc_{st.session_state.quiz_version}",
        )
        safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", meta.get("topic", "ai_quiz").lower()).strip("_")[:32] or "ai_quiz"
        answers_for_csv = st.session_state.user_answers if st.session_state.submitted else None

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            json_data = json.dumps({"meta": meta, "questions": quiz}, indent=2, ensure_ascii=False)
            st.download_button(
                "JSON",
                data=json_data,
                file_name=f"{safe_slug}.json",
                mime="application/json",
                use_container_width=True,
            )
        with c2:
            md_data = build_markdown_export(quiz, meta, include_answers=include_answers)
            st.download_button(
                "Markdown",
                data=md_data,
                file_name=f"{safe_slug}.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with c3:
            csv_data = build_csv_bytes(quiz, answers=answers_for_csv)
            st.download_button(
                "CSV",
                data=csv_data,
                file_name=f"{safe_slug}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with c4:
            html_data = build_html_export(quiz, meta, include_answers=include_answers)
            st.download_button(
                "HTML (Print)",
                data=html_data,
                file_name=f"{safe_slug}.html",
                mime="text/html",
                use_container_width=True,
            )
        with c5:
            pdf_bytes = build_pdf_bytes(quiz, meta, include_answers=include_answers)
            if pdf_bytes is not None:
                st.download_button(
                    "PDF",
                    data=pdf_bytes,
                    file_name=f"{safe_slug}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            else:
                st.button("PDF (N/A)", disabled=True, use_container_width=True, help="Non-Latin script detected (e.g. Urdu/Arabic/Hindi). Use HTML (Print) -> Save as PDF.")
        if pdf_bytes is None:
            st.caption("Tip: For Urdu, Arabic, or Hindi quizzes, download **HTML (Print)** and press Ctrl+P / Save as PDF for proper script rendering.")


def render_exam_mode(quiz: list[dict[str, Any]], version: int, enable_timer: bool, time_limit_min: int) -> None:
    if enable_timer and not st.session_state.submitted and st.session_state.quiz_start_time:
        render_live_timer(time_limit_min, st.session_state.quiz_start_time)

    with st.form(key=f"exam_form_{version}"):
        selected: dict[int, Any] = {}
        for idx, q in enumerate(quiz):
            with st.container(border=True):
                render_badges(q)
                st.markdown(f"**{idx + 1}. {q['question']}**")

                if q["type"] in {"mcq", "true_false"}:
                    choice = st.radio(
                        label=f"Question {idx + 1}",
                        options=list(range(len(q["options"]))),
                        format_func=lambda i, opts=q["options"]: opts[i],
                        index=None,
                        key=f"exam_q_{version}_{idx}",
                        label_visibility="collapsed",
                    )
                    selected[idx] = choice
                else:
                    ans_text = st.text_input(
                        label=f"Your answer for Question {idx + 1}",
                        placeholder="Type your answer here...",
                        key=f"exam_txt_{version}_{idx}",
                        label_visibility="collapsed",
                    )
                    selected[idx] = ans_text.strip() if ans_text.strip() else None

                with st.expander("Need a hint?"):
                    st.caption(q["hint"])

        allow_partial = st.checkbox("Allow submitting with unanswered questions", value=False)
        submit_quiz = st.form_submit_button("Submit Exam & Grade", type="primary", use_container_width=True)

    if submit_quiz:
        unanswered = [i + 1 for i, ans in selected.items() if ans is None]
        if unanswered and not allow_partial:
            st.warning(f"Please answer all questions before submitting (missing: {unanswered}).")
        else:
            st.session_state.user_answers = selected
            st.session_state.submitted = True
            if st.session_state.quiz_start_time is not None:
                st.session_state.elapsed_seconds = time.time() - st.session_state.quiz_start_time
            st.rerun()


def render_practice_mode(quiz: list[dict[str, Any]], version: int) -> None:
    total = len(quiz)
    idx = min(max(0, st.session_state.practice_index), total - 1)
    st.session_state.practice_index = idx
    q = quiz[idx]

    checked_count = len(st.session_state.practice_checked)
    running_correct = sum(
        1
        for i, is_done in st.session_state.practice_checked.items()
        if is_done and is_answer_correct(quiz[i], st.session_state.practice_answers.get(i))
    )

    p1, p2, p3 = st.columns(3)
    p1.metric("Question", f"{idx + 1} / {total}")
    p2.metric("Checked", f"{checked_count} / {total}")
    p3.metric("Running Score", f"{running_correct} / {checked_count}" if checked_count else "—")
    st.progress((idx + 1) / total)

    already_checked = st.session_state.practice_checked.get(idx, False)

    with st.container(border=True):
        render_badges(q)
        st.markdown(f"### Q{idx + 1}. {q['question']}")

        if q["type"] in {"mcq", "true_false"}:
            saved_ans = st.session_state.practice_answers.get(idx)
            choice = st.radio(
                label=f"Practice Q{idx + 1}",
                options=list(range(len(q["options"]))),
                format_func=lambda i, opts=q["options"]: opts[i],
                index=saved_ans if isinstance(saved_ans, int) else None,
                disabled=already_checked,
                key=f"prac_q_{version}_{idx}",
                label_visibility="collapsed",
            )
            current_ans: Any = choice
        else:
            saved_text = st.session_state.practice_answers.get(idx, "")
            ans_text = st.text_input(
                label=f"Practice Text Q{idx + 1}",
                value=str(saved_text or ""),
                placeholder="Type your answer...",
                disabled=already_checked,
                key=f"prac_txt_{version}_{idx}",
                label_visibility="collapsed",
            )
            current_ans = ans_text.strip() if ans_text.strip() else None

        hcol, ccol = st.columns([1, 2])
        with hcol:
            if st.button("Toggle Hint", key=f"hint_btn_{version}_{idx}", use_container_width=True):
                st.session_state.practice_hints[idx] = not st.session_state.practice_hints.get(idx, False)
        with ccol:
            if not already_checked:
                if st.button("Check Answer", type="primary", key=f"chk_btn_{version}_{idx}", use_container_width=True):
                    if current_ans is None:
                        st.warning("Please choose or type an answer first.")
                    else:
                        st.session_state.practice_answers[idx] = current_ans
                        st.session_state.practice_checked[idx] = True
                        st.rerun()

        if st.session_state.practice_hints.get(idx, False):
            st.info(f"**Hint:** {q['hint']}")

        if already_checked:
            user_val = st.session_state.practice_answers.get(idx)
            if is_answer_correct(q, user_val):
                st.success(f"**Correct!** Answer: **{q['correct_answer']}**\n\n{q['explanation']}")
            else:
                st.error(
                    f"**Incorrect.** You answered: *{format_user_answer(q, user_val)}* | "
                    f"Correct answer: **{q['correct_answer']}**\n\n{q['explanation']}"
                )

    nav1, nav2, nav3 = st.columns([1, 1, 1.4])
    with nav1:
        if st.button("Previous", disabled=(idx == 0), use_container_width=True):
            st.session_state.practice_index = idx - 1
            st.rerun()
    with nav2:
        if st.button("Next", disabled=(idx == total - 1), use_container_width=True):
            st.session_state.practice_index = idx + 1
            st.rerun()
    with nav3:
        if st.button("Finish & View Analytics", disabled=(checked_count == 0), use_container_width=True):
            st.session_state.user_answers = dict(st.session_state.practice_answers)
            st.session_state.submitted = True
            if st.session_state.quiz_start_time is not None:
                st.session_state.elapsed_seconds = time.time() - st.session_state.quiz_start_time
            st.rerun()


def render_flashcards_mode(quiz: list[dict[str, Any]], version: int) -> None:
    total = len(quiz)
    known_count = sum(1 for v in st.session_state.flashcard_status.values() if v == "known")
    review_count = sum(1 for v in st.session_state.flashcard_status.values() if v == "review")

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Cards", total)
    m2.metric("Mastered", known_count)
    m3.metric("Need Review", review_count)
    st.progress(known_count / total if total else 0.0)

    for idx, q in enumerate(quiz):
        revealed = st.session_state.flashcard_revealed.get(idx, False)
        status = st.session_state.flashcard_status.get(idx)
        status_tag = " — Mastered" if status == "known" else (" — Review Later" if status == "review" else "")

        with st.container(border=True):
            render_badges(q)
            st.markdown(f"**Card {idx + 1}{status_tag}**")
            st.markdown(f"#### {q['question']}")

            if q["type"] in {"mcq", "true_false"}:
                st.caption("Options: " + " | ".join(q["options"]))

            b1, b2, b3 = st.columns([1.4, 1, 1])
            with b1:
                if st.button(
                    "Hide Answer" if revealed else "Flip / Reveal Answer",
                    key=f"fc_flip_{version}_{idx}",
                    use_container_width=True,
                ):
                    st.session_state.flashcard_revealed[idx] = not revealed
                    st.rerun()
            with b2:
                if st.button("Got It", key=f"fc_know_{version}_{idx}", use_container_width=True):
                    st.session_state.flashcard_status[idx] = "known"
                    st.rerun()
            with b3:
                if st.button("Review Later", key=f"fc_rev_{version}_{idx}", use_container_width=True):
                    st.session_state.flashcard_status[idx] = "review"
                    st.rerun()

            if revealed:
                st.success(f"**Answer:** {q['correct_answer']}\n\n{q['explanation']}")


def render_results_and_analytics(
    quiz: list[dict[str, Any]],
    api_key: str,
    model_id: str,
    time_limit_min: int,
    enable_timer: bool,
) -> None:
    score, pct, results = evaluate_quiz(quiz, st.session_state.user_answers)
    elapsed = st.session_state.elapsed_seconds
    grade = compute_grade(pct)
    record_history_once(score, pct, len(quiz), elapsed)

    st.divider()
    st.subheader("Results & Performance Analytics")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Score", f"{score} / {len(quiz)}")
    c2.metric("Accuracy", f"{pct:.0f}%")
    c3.metric("Grade", grade)
    time_delta = None
    if enable_timer and elapsed is not None:
        time_delta = "On Time" if elapsed <= time_limit_min * 60 else "Over Time"
    c4.metric("Time Taken", format_duration(elapsed), delta=time_delta)

    st.progress(pct / 100.0)
    if pct >= 90:
        st.balloons()

    # Subtopic accuracy breakdown chart
    subtopic_stats: dict[str, list[int]] = {}
    for r in results:
        st_name = r["question"]["subtopic"]
        if st_name not in subtopic_stats:
            subtopic_stats[st_name] = [0, 0]
        subtopic_stats[st_name][1] += 1
        if r["correct"]:
            subtopic_stats[st_name][0] += 1

    if len(subtopic_stats) > 1:
        chart_rows = [
            {
                "Subtopic": name,
                "Accuracy %": round((vals[0] / vals[1]) * 100, 1),
                "Correct": vals[0],
                "Total": vals[1],
            }
            for name, vals in subtopic_stats.items()
        ]
        df = pd.DataFrame(chart_rows).sort_values("Accuracy %", ascending=True)
        st.markdown("**Accuracy by Subtopic**")
        st.bar_chart(df.set_index("Subtopic")["Accuracy %"])

    missed_items = [r for r in results if not r["correct"]]

    # Action buttons row
    ac1, ac2 = st.columns(2)
    with ac1:
        if missed_items:
            if st.button(f"Retry {len(missed_items)} Wrong Question(s)", type="primary", use_container_width=True):
                retry_qs = shuffle_mcq_options([copy.deepcopy(r["question"]) for r in missed_items])
                meta = copy.deepcopy(st.session_state.quiz_meta)
                meta["topic"] = f"{meta.get('topic', 'Quiz')} (Retry Wrong)"
                meta["created_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                activate_new_quiz(retry_qs, meta)
                st.rerun()
        else:
            st.success("Perfect score! No wrong answers to retry.")
    with ac2:
        if missed_items and st.button("Generate AI Study Plan for Weak Areas", use_container_width=True):
            if not api_key:
                st.error("Enter your Groq API key in the sidebar to generate a study plan.")
            else:
                with st.spinner("Building your personalized study plan..."):
                    try:
                        plan = generate_study_plan(
                            api_key=api_key,
                            model_id=model_id,
                            topic=st.session_state.quiz_meta.get("topic", "Quiz Topic"),
                            language=st.session_state.quiz_meta.get("language", "English"),
                            missed_items=missed_items,
                        )
                        st.session_state.study_plan = plan
                    except (AuthenticationError, RateLimitError, APIError) as exc:
                        st.error(f"Could not generate study plan: {exc}")

    if st.session_state.study_plan:
        with st.container(border=True):
            st.markdown("### Personalized Study Plan")
            st.markdown(st.session_state.study_plan)

    st.subheader("Detailed Answer Review")
    filter_choice = st.radio(
        "Filter review:",
        ["All Questions", "Incorrect Only", "Correct Only"],
        horizontal=True,
        key=f"rev_filter_{st.session_state.quiz_version}",
    )

    shown = 0
    for r in results:
        if filter_choice == "Incorrect Only" and r["correct"]:
            continue
        if filter_choice == "Correct Only" and not r["correct"]:
            continue
        shown += 1
        q = r["question"]
        idx = r["idx"]
        header = f"Q{idx + 1}: {q['question']}"
        if r["correct"]:
            st.success(f"**{header}**\n\nCorrect Answer: **{q['correct_answer']}**\n\n{q['explanation']}")
        else:
            st.error(
                f"**{header}**\n\nYour Answer: *{r['user_display']}* | "
                f"Correct Answer: **{q['correct_answer']}**\n\n{q['explanation']}"
            )
    if shown == 0:
        st.info("No questions match this filter.")


def render_history_section() -> None:
    if not st.session_state.history:
        st.info("Completed quizzes from this session will appear here. (Export JSON/CSV/PDF to save permanently.)")
        return

    for i, entry in enumerate(st.session_state.history):
        with st.container(border=True):
            col_a, col_b, col_c = st.columns([3, 1.5, 1])
            with col_a:
                st.markdown(f"**{entry['topic']}**")
                st.caption(f"{entry['timestamp']} • {entry['difficulty']} • {entry['model']}")
            with col_b:
                st.markdown(f"**{entry['score']}/{entry['total']} ({entry['pct']}%) — {entry['grade']}**")
                st.caption(f"Time: {entry['elapsed']}")
            with col_c:
                if st.button("Load Quiz", key=f"hist_load_{i}", use_container_width=True):
                    activate_new_quiz(copy.deepcopy(entry["quiz"]), copy.deepcopy(entry["meta"]))
                    st.rerun()


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="AI Quiz Generator",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_state()

    # Hero Header
    st.markdown(
        f"""
        <div class="hero-box">
            <div class="hero-title">🧠 AI Quiz Generator <span style="font-size:1rem;opacity:0.7;">v{APP_VERSION}</span></div>
            <p class="hero-subtitle">Turn any topic, lecture notes, PDF, or DOCX into interactive quizzes, flashcards, analytics, and personalized study plans — powered by Groq's free tier.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Configuration
    with st.sidebar:
        st.header("Configuration")
        default_key = get_api_key()
        api_key = st.text_input(
            "Groq API Key",
            value=default_key,
            type="password",
            help="Create a free key at console.groq.com/keys (no credit card required).",
        )

        model_id = st.selectbox(
            "Free Groq Model",
            options=list(FREE_MODELS.keys()),
            format_func=lambda m: FREE_MODELS[m]["label"],
        )

        st.divider()
        st.subheader("Quiz Design")
        question_type = st.selectbox(
            "Question Type",
            options=list(QUESTION_TYPES.keys()),
            format_func=lambda k: QUESTION_TYPES[k],
        )
        num_questions = st.slider("Number of Questions", min_value=3, max_value=20, value=6)
        difficulty = st.select_slider(
            "Difficulty",
            options=["Easy", "Medium", "Hard", "Adaptive Mix"],
            value="Medium",
        )
        bloom_level = st.selectbox("Bloom's Taxonomy Level", options=BLOOM_LEVELS)
        language = st.selectbox("Output Language", options=LANGUAGES)

        st.divider()
        st.subheader("Exam Options")
        shuffle_options = st.toggle("Shuffle MCQ Options", value=True)
        enable_timer = st.toggle("Enable Countdown Timer", value=False)
        time_limit_min = st.slider(
            "Time Limit (minutes)",
            min_value=1,
            max_value=60,
            value=10,
            disabled=not enable_timer,
        )

        st.divider()
        st.caption(
            "Free-tier limits apply per Groq organization. "
            "Check your live quotas under **Limits** in the Groq Console."
        )

    # Top-level Navigation Tabs
    tab_create, tab_import, tab_history = st.tabs(["Create Quiz", "Import Saved JSON", "Session History"])

    with tab_create:
        source_mode = st.radio(
            "Choose Input Source",
            ["Topic / Prompt", "Paste Study Notes", "Upload Document (PDF / DOCX / TXT / MD)"],
            horizontal=True,
        )

        raw_source = ""
        topic_label = ""
        focus_area = ""

        if source_mode == "Topic / Prompt":
            c1, c2 = st.columns([2, 1.5])
            with c1:
                topic_input = st.text_input(
                    "Topic",
                    placeholder="e.g., Python Decorators, Photosynthesis, World War II, SQL Joins...",
                )
            with c2:
                focus_area = st.text_input(
                    "Optional Focus / Subtopics",
                    placeholder="e.g., Focus on practical coding examples",
                )
            raw_source = topic_input.strip()
            topic_label = topic_input.strip()[:70]

        elif source_mode == "Paste Study Notes":
            notes_input = st.text_area(
                "Paste lecture notes, textbook text, or article",
                placeholder="Paste your study material here...",
                height=190,
            )
            focus_area = st.text_input(
                "Optional Custom Instructions",
                placeholder="e.g., Emphasize dates, formulas, or definitions",
            )
            raw_source = notes_input.strip()
            topic_label = (notes_input.strip().splitlines()[0][:65] if raw_source else "Study Notes Quiz")
            if raw_source:
                st.caption(f"Input size: {len(raw_source):,} characters (max sent to model: {MAX_SOURCE_CHARS:,}).")

        else:
            uploaded = st.file_uploader(
                "Upload your document",
                type=["pdf", "docx", "txt", "md"],
                help="Text is extracted securely in memory and never permanently stored.",
            )
            focus_area = st.text_input(
                "Optional Focus (e.g., Chapter 2 concepts only)",
                placeholder="Optional extra instructions...",
            )
            if uploaded is not None:
                try:
                    extracted, file_kind = extract_text_from_upload(uploaded)
                    raw_source = extracted
                    topic_label = os.path.splitext(uploaded.name)[0][:65]
                    st.success(f"Extracted **{len(extracted):,}** characters from **{uploaded.name}** ({file_kind}).")
                    with st.expander("Preview extracted text"):
                        st.text(extracted[:1500] + ("..." if len(extracted) > 1500 else ""))
                except Exception as exc:
                    st.error(f"Could not read file: {exc}")

        col_gen, col_clear = st.columns([2.5, 1])
        with col_gen:
            generate_clicked = st.button("Generate Quiz", type="primary", use_container_width=True)
        with col_clear:
            clear_clicked = st.button("Clear Current Quiz", use_container_width=True)

        if clear_clicked:
            st.session_state.quiz = []
            st.session_state.quiz_meta = {}
            st.session_state.submitted = False
            st.session_state.user_answers = {}
            st.session_state.study_plan = ""
            st.session_state.quiz_version += 1
            st.rerun()

        if generate_clicked:
            if not api_key:
                st.error("Please enter your Groq API key in the sidebar (or set GROQ_API_KEY in Streamlit Secrets / .env).")
            elif len(raw_source) < 3:
                st.warning("Please enter a topic, paste notes, or upload a readable document first.")
            else:
                trimmed_source, was_trimmed = truncate_source_text(raw_source)
                if was_trimmed:
                    st.info(
                        f"Long material was trimmed to the first {MAX_SOURCE_CHARS:,} characters to stay within free-tier token limits."
                    )
                with st.spinner("Crafting your quiz with Groq..."):
                    try:
                        questions = generate_quiz(
                            api_key=api_key,
                            model_id=model_id,
                            source_text=trimmed_source,
                            num_questions=num_questions,
                            difficulty=difficulty,
                            question_type=question_type,
                            bloom_level=bloom_level,
                            language=language,
                            focus_area=focus_area,
                            shuffle_options=shuffle_options,
                        )
                        meta = {
                            "topic": topic_label or "AI Quiz",
                            "difficulty": difficulty,
                            "question_type": QUESTION_TYPES[question_type],
                            "bloom_level": bloom_level,
                            "language": language,
                            "model_id": model_id,
                            "model_label": FREE_MODELS[model_id]["label"],
                            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        }
                        activate_new_quiz(questions, meta)
                        st.toast(f"Generated {len(questions)} questions!", icon="✅")
                    except AuthenticationError:
                        st.error("Invalid Groq API key. Double-check your key at console.groq.com/keys.")
                    except RateLimitError:
                        st.error(
                            "Groq free-tier rate limit reached. Wait a few seconds, reduce question count, or switch to a smaller model (e.g., GPT-OSS 20B)."
                        )
                    except APIError as exc:
                        st.error(f"Groq API error: {exc.message}")
                    except (json.JSONDecodeError, ValueError) as exc:
                        st.error(f"Could not parse model output ({exc}). Please try generating again.")

    with tab_import:
        st.markdown("Upload a `.json` quiz file exported from this app to retake or review it **without using API tokens**.")
        import_file = st.file_uploader("Upload Quiz JSON", type=["json"], key="import_json_uploader")
        if import_file is not None and st.button("Load Imported Quiz", type="primary"):
            try:
                raw_json = json.loads(import_file.getvalue().decode("utf-8"))
                imported_qs = validate_questions(raw_json)
                imported_meta = raw_json.get("meta") if isinstance(raw_json.get("meta"), dict) else {}
                imported_meta.setdefault("topic", raw_json.get("topic", "Imported Quiz"))
                imported_meta.setdefault("difficulty", "Medium")
                imported_meta.setdefault("language", "English")
                imported_meta.setdefault("created_at", datetime.now().strftime("%Y-%m-%d %H:%M"))
                activate_new_quiz(imported_qs, imported_meta)
                st.success(f"Loaded **{len(imported_qs)}** questions! Scroll down to start.")
                st.rerun()
            except Exception as exc:
                st.error(f"Invalid quiz JSON file: {exc}")

    with tab_history:
        render_history_section()

    # Active Quiz Workspace
    quiz: list[dict[str, Any]] = st.session_state.quiz
    if not quiz:
        return

    meta = st.session_state.quiz_meta
    version = st.session_state.quiz_version

    st.divider()
    st.subheader(f"{meta.get('topic', 'Generated Quiz')} ({len(quiz)} Questions)")
    st.caption(
        f"Difficulty: {meta.get('difficulty', 'Medium')} | Language: {meta.get('language', 'English')} | "
        f"Model: {meta.get('model_label', meta.get('model_id', 'Saved Quiz'))}"
    )

    render_export_center(quiz, meta)

    study_mode = st.radio(
        "Study Mode",
        ["Exam Mode (All at Once)", "Practice Mode (One-by-One)", "Flashcards Mode"],
        horizontal=True,
        key="study_mode_selector",
    )

    if study_mode == "Exam Mode (All at Once)":
        render_exam_mode(quiz, version, enable_timer, time_limit_min)
    elif study_mode == "Practice Mode (One-by-One)":
        render_practice_mode(quiz, version)
    else:
        render_flashcards_mode(quiz, version)

    if st.session_state.submitted and study_mode != "Flashcards Mode":
        render_results_and_analytics(quiz, api_key, model_id, time_limit_min, enable_timer)

    st.markdown(
        '<div class="footer-note">Built with Streamlit &amp; Groq Free-Tier API &bull; Keys stay strictly in your session / secrets.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
