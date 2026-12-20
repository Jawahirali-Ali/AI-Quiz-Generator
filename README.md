# AI Quiz Generator

An interactive, full-featured quiz platform powered by **Streamlit** and **Groq's free-tier LLM API**. Turn any topic, lecture notes, PDF, or Word document into graded exams, guided practice sessions, flashcards, analytics, and personalized study plans in seconds.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://ai-quiz-generator-1st.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Groq](https://img.shields.io/badge/Powered%20by-Groq%20API-F55036?style=for-the-badge)](https://console.groq.com/)

### Try It Live
**[https://ai-quiz-generator-1st.streamlit.app/](https://ai-quiz-generator-1st.streamlit.app/)**

> *Bring your own free Groq API key (no credit card required) from [console.groq.com/keys](https://console.groq.com/keys) and paste it into the sidebar to start generating quizzes immediately.*

<!-- Optional: Add a screenshot of your deployed app to docs/screenshot.png and uncomment below -->
<!-- ![App Screenshot](docs/screenshot.png) -->

---

## Features

- **Multi-Source Input**
  - Generate from a **Topic / Prompt** with optional focus instructions
  - Paste raw **lecture notes or articles**
  - Upload **PDF, DOCX, TXT, or Markdown** files (parsed securely in memory)
- **Customizable Quiz Generation**
  - Question types: **Multiple Choice (4 options)**, **True / False**, **Fill in the Blank**, or **Mixed Mode**
  - 3 to 20 questions per quiz
  - Difficulty: **Easy**, **Medium**, **Hard**, or **Adaptive Mix** (progressive difficulty)
  - **Bloom's Taxonomy** cognitive level selector (*Remember, Understand, Apply, Analyze*)
  - **8 Output Languages**: English, Urdu, Roman Urdu, Arabic, Hindi, Spanish, French, German
  - Option shuffling and optional **live countdown timer**
- **3 Interactive Study Modes**
  - **Exam Mode** — Answer everything at once and submit for full grading
  - **Practice Mode** — One-by-one mode with hints, instant feedback, and running score
  - **Flashcards Mode** — Flip/reveal revision cards with *Mastered / Review Later* tracking
- **Analytics & AI Study Coach**
  - Score, accuracy %, letter grade, and time taken
  - **Subtopic accuracy breakdown chart**
  - One-click **Retry Wrong Questions Only**
  - **AI Personalized Study Plan** targeting your missed concepts
  - **Session History** to reload past quizzes during your session
- **Export & Import Center**
  - Download quizzes in **JSON**, **Markdown**, **CSV** (Excel UTF-8 compatible), **Printable HTML** (with RTL/Unicode support for Urdu & Arabic), and **PDF**
  - **Import saved JSON quizzes** to retake or review anytime without using API quota

---

## Supported Free-Tier Groq Models

| Model ID | Best For | Thinking / Reasoning Setting |
|---|---|---|
| `openai/gpt-oss-120b` | Highest question quality & accuracy | `reasoning_effort="low"` |
| `openai/gpt-oss-20b` | Fastest generation & lower latency | `reasoning_effort="low"` |
| `qwen/qwen3.8-27b` | Great multilingual support & minimal token use | `reasoning_effort="none"` |

> *Note: Free-tier rate limits apply per Groq organization and may change over time. Check your live quotas under **Limits** in the Groq Console.*

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend & App Framework | [Streamlit](https://streamlit.io/) |
| LLM Inference | [Groq Python SDK](https://console.groq.com/docs) |
| Document Parsing | `pypdf`, `python-docx` |
| Exports & Charts | `fpdf2`, `pandas`, built-in HTML/CSV/JSON/MD |
| Config & Secrets | `python-dotenv`, Streamlit Secrets |

---

## Project Structure

```text
.
├── app.py                  # Main Streamlit application (v2.0)
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
└── .streamlit/
    └── config.toml         # Optional theme & upload limit config
