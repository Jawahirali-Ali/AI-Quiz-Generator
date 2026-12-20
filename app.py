import json
import os
import re
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from groq import APIError, AuthenticationError, Groq, RateLimitError

load_dotenv()

# Current free-tier text models on Groq (no credit card required)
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


def get_api_key() -> str:
    """Resolve GROQ_API_KEY from environment/.env or Streamlit secrets."""
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("GROQ_API_KEY", "")).strip()
    except Exception:
        return ""


def parse_json_payload(raw_text: str) -> dict[str, Any]:
    """Parse JSON safely, stripping accidental markdown fences if present."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


def validate_questions(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Ensure the returned quiz matches the expected schema."""
    questions = payload.get("questions")
    if not isinstance(questions, list) or not questions:
        raise ValueError("Model returned no questions.")

    validated: list[dict[str, Any]] = []
    for idx, item in enumerate(questions, start=1):
        question_text = str(item.get("question", "")).strip()
        options = item.get("options")
        answer_index = item.get("answer_index")
        explanation = str(item.get("explanation", "")).strip()

        if (
            not question_text
            or not isinstance(options, list)
            or len(options) != 4
            or not isinstance(answer_index, int)
            or not (0 <= answer_index < 4)
        ):
            raise ValueError(f"Question {idx} had an invalid format.")

        validated.append(
            {
                "question": question_text,
                "options": [str(opt).strip() for opt in options],
                "answer_index": answer_index,
                "explanation": explanation or "No explanation provided.",
            }
        )
    return validated


def generate_quiz(
    api_key: str,
    model_id: str,
    source_text: str,
    num_questions: int,
    difficulty: str,
) -> list[dict[str, Any]]:
    """Call Groq Chat Completions API and return validated quiz questions."""
    client = Groq(api_key=api_key)
    reasoning_effort = FREE_MODELS[model_id]["reasoning_effort"]

    # Putting all instructions in the user message follows Groq's guidance
    # for reasoning models like Qwen 3.8 27B and GPT-OSS.
    prompt = f"""You are an expert quiz writer.
Create exactly {num_questions} multiple-choice questions at "{difficulty}" difficulty based on the topic or study material below.

Rules:
- Each question must have exactly 4 distinct options.
- Only one option is correct.
- "answer_index" must be an integer from 0 to 3 pointing to the correct option in "options".
- Do NOT prefix options with "A)", "B)", etc.
- Include a concise 1-2 sentence explanation for the correct answer.
- Return ONLY a valid JSON object matching this exact schema:
{{
  "questions": [
    {{
      "question": "Question text here?",
      "options": ["Option 1", "Option 2", "Option 3", "Option 4"],
      "answer_index": 0,
      "explanation": "Brief explanation of why this option is correct."
    }}
  ]
}}

Topic / Study Material:
\"\"\"{source_text.strip()}\"\"\""""

    completion = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.6,
        max_completion_tokens=4096,
        response_format={"type": "json_object"},
        reasoning_format="hidden",
        reasoning_effort=reasoning_effort,
    )

    content = completion.choices[0].message.content or ""
    data = parse_json_payload(content)
    return validate_questions(data)


def init_state() -> None:
    defaults = {
        "quiz": [],
        "quiz_version": 0,
        "submitted": False,
        "user_answers": {},
        "last_topic": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def main() -> None:
    st.set_page_config(page_title="AI Quiz Generator", page_icon="🧠", layout="centered")
    init_state()

    st.title("AI Quiz Generator")
    st.caption("Generate interactive multiple-choice quizzes using Groq's free-tier models.")

    with st.sidebar:
        st.header("Settings")

        default_key = get_api_key()
        api_key = st.text_input(
            "Groq API Key",
            value=default_key,
            type="password",
            help="Create a free key at console.groq.com/keys (no credit card required).",
        )

        model_id = st.selectbox(
            "Free Model",
            options=list(FREE_MODELS.keys()),
            format_func=lambda m: FREE_MODELS[m]["label"],
        )

        num_questions = st.slider("Number of questions", min_value=3, max_value=15, value=5)
        difficulty = st.select_slider(
            "Difficulty", options=["Easy", "Medium", "Hard"], value="Medium"
        )

        st.divider()
        st.caption(
            "Free-tier rate limits apply per Groq organization. "
            "Check your current quotas in the Groq Console under Limits."
        )

    source_text = st.text_area(
        "Enter a topic or paste study notes",
        placeholder="e.g., Photosynthesis, World War II causes, Python decorators, or paste lecture notes...",
        height=140,
    )

    col_gen, col_clear = st.columns([2, 1])
    with col_gen:
        generate_clicked = st.button("Generate Quiz", type="primary", use_container_width=True)
    with col_clear:
        clear_clicked = st.button("Clear Quiz", use_container_width=True)

    if clear_clicked:
        st.session_state.quiz = []
        st.session_state.submitted = False
        st.session_state.user_answers = {}
        st.session_state.quiz_version += 1
        st.rerun()

    if generate_clicked:
        if not api_key:
            st.error("Please enter your Groq API key in the sidebar (or set GROQ_API_KEY in .env).")
        elif len(source_text.strip()) < 3:
            st.warning("Please enter a topic or paste some study notes first.")
        else:
            with st.spinner("Generating your quiz..."):
                try:
                    questions = generate_quiz(
                        api_key=api_key,
                        model_id=model_id,
                        source_text=source_text,
                        num_questions=num_questions,
                        difficulty=difficulty,
                    )
                    st.session_state.quiz = questions
                    st.session_state.submitted = False
                    st.session_state.user_answers = {}
                    st.session_state.last_topic = source_text.strip()[:60]
                    st.session_state.quiz_version += 1
                except AuthenticationError:
                    st.error("Invalid Groq API key. Verify your key at console.groq.com/keys.")
                except RateLimitError:
                    st.error(
                        "Rate limit reached on your Groq free tier. Wait a moment and try again, "
                        "or reduce the number of questions."
                    )
                except APIError as exc:
                    st.error(f"Groq API error: {exc.message}")
                except (json.JSONDecodeError, ValueError) as exc:
                    st.error(f"Could not parse quiz JSON ({exc}). Try clicking Generate Quiz again.")

    quiz: list[dict[str, Any]] = st.session_state.quiz
    if not quiz:
        return

    st.divider()
    st.subheader(f"Quiz ({len(quiz)} Questions)")

    # Allow downloading the raw JSON quiz
    st.download_button(
        label="Download Quiz (JSON)",
        data=json.dumps({"topic": st.session_state.last_topic, "questions": quiz}, indent=2),
        file_name="ai_quiz.json",
        mime="application/json",
    )

    version = st.session_state.quiz_version
    with st.form(key=f"quiz_form_{version}"):
        selected: dict[int, int | None] = {}
        for idx, q in enumerate(quiz):
            st.markdown(f"**{idx + 1}. {q['question']}**")
            choice = st.radio(
                label=f"Question {idx + 1}",
                options=q["options"],
                index=None,
                key=f"q_{version}_{idx}",
                label_visibility="collapsed",
            )
            selected[idx] = q["options"].index(choice) if choice is not None else None
            st.write("")

        submit_quiz = st.form_submit_button("Submit Answers", type="primary")

    if submit_quiz:
        unanswered = [i + 1 for i, ans in selected.items() if ans is None]
        if unanswered:
            st.warning(f"Please answer all questions before submitting (missing: {unanswered}).")
        else:
            st.session_state.user_answers = selected
            st.session_state.submitted = True

    if st.session_state.submitted:
        score = 0
        for idx, q in enumerate(quiz):
            if st.session_state.user_answers.get(idx) == q["answer_index"]:
                score += 1

        pct = int((score / len(quiz)) * 100)
        st.divider()
        st.metric(label="Final Score", value=f"{score} / {len(quiz)}", delta=f"{pct}%")
        st.progress(score / len(quiz))

        st.subheader("Answer Review")
        for idx, q in enumerate(quiz):
            user_idx = st.session_state.user_answers.get(idx)
            correct_idx = q["answer_index"]
            correct_text = q["options"][correct_idx]
            user_text = q["options"][user_idx] if user_idx is not None else "No answer"

            if user_idx == correct_idx:
                st.success(f"**Q{idx + 1}: Correct** — {correct_text}\n\n{q['explanation']}")
            else:
                st.error(
                    f"**Q{idx + 1}: Incorrect** — You chose: *{user_text}* | "
                    f"Correct answer: **{correct_text}**\n\n{q['explanation']}"
                )


if __name__ == "__main__":
    main()
