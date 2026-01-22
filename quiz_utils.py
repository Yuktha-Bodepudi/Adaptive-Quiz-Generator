# quiz_utils.py
import os
import json
import re
import textwrap
from typing import List, Dict, Any, Tuple, Optional

import fitz  # PyMuPDF
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# How much PDF text is given to the model per call
MAX_CONTEXT_CHARS = 80000


#  PDF TEXT & CONTEXT BUILDING 

def extract_text(files) -> str:
    """
    Extract plain text from one or more uploaded PDF files.

    We:
    - Read each PDF once.
    - Attach a header like "=== FILE: name ===" before its content.
    - Return ONE big string that contains all files, clearly separated.
    """
    parts = []

    for f in files:
        try:
            fname = getattr(f, "name", "uploaded.pdf")
            doc = fitz.open(stream=f.read(), filetype="pdf")
            text = ""
            for page in doc:
                text += page.get_text()
            text = text.strip()
            if not text:
                continue

            parts.append(f"=== FILE: {fname} ===\n\n{text}")
        except Exception:
            # If one PDF is corrupt or fails, skip it instead of crashing everything
            continue

    return "\n\n\n".join(parts)


def _build_context(text: str, max_chars: int = MAX_CONTEXT_CHARS) -> str:
    """
    Build a context string from possibly long text that contains multiple PDFs.

    GOAL:
    - Ensure **each uploaded PDF** contributes *some* content.
    - Stay within max_chars so we don't blow up the LLM context.

    We rely on the "=== FILE: ... ===" headers inserted by extract_text().
    For each file block, we take up to an equal share of characters.
    """
    text = (text or "").strip()
    if not text:
        return ""

    # If it's already short enough, just return as-is
    if len(text) <= max_chars:
        return text

    # Split into blocks per file
    lines = text.splitlines(keepends=True)
    blocks = []
    current_header = None
    current_body_lines = []

    for line in lines:
        if line.startswith("=== FILE:"):
            # save previous block
            if current_header is not None:
                blocks.append((current_header, "".join(current_body_lines)))
            current_header = line
            current_body_lines = []
        else:
            current_body_lines.append(line)

    # last block
    if current_header is not None:
        blocks.append((current_header, "".join(current_body_lines)))

    # If  somehow didn't detect headers, fall back to dumb truncation
    if not blocks:
        return text[:max_chars]

    # Share context budget across blocks
    per_block = max_chars // len(blocks)
    context_parts = []
    for header, body in blocks:
        snippet = body[:per_block]
        context_parts.append(header + snippet)

    return "\n\n".join(context_parts)


#  JSON HELPER 

def _safe_json_from_llm(raw: str):
    """
    Take the raw LLM string and try hard to turn it into Python JSON.
    Handles ```json fences and extra prose around the array/object.
    """
    cleaned = (raw or "").strip()

    # Strip ```json / ``` fences if present
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        if cleaned.endswith("```"):
            cleaned = cleaned[: cleaned.rfind("```")]
        cleaned = cleaned.strip()

    # If it still doesn't start with [ or {, try to slice from first bracket
    if not (cleaned.startswith("[") or cleaned.startswith("{")):
        starts = [cleaned.find("["), cleaned.find("{")]
        starts = [i for i in starts if i != -1]
        ends = [cleaned.rfind("]"), cleaned.rfind("}")]
        end = max(ends) if any(e != -1 for e in ends) else -1
        if starts and end != -1:
            start = min(starts)
            cleaned = cleaned[start: end + 1]

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise ValueError(f"LLM returned malformed JSON: {e}") from e

    # expect either a list or {"questions": [...]}
    if isinstance(data, dict) and "questions" in data:
        return data["questions"]
    if isinstance(data, list):
        return data

    raise ValueError("JSON structure not recognized from LLM output.")


# QUESTION NORMALIZATION 

def _normalize_questions(raw_list: List[Dict[str, Any]], n_questions: int) -> List[Dict[str, Any]]:
    """
    Normalize LLM questions into a clean internal format.

    NOTE: we keep a 'topic' field so follow-up quizzes can
    actually target weak concepts.
    """
    normalized: List[Dict[str, Any]] = []

    for q in raw_list[:n_questions]:
        q_type = (q.get("type") or "mcq").lower()
        if q_type not in {"mcq", "short", "blank"}:
            q_type = "mcq"

        question_text = str(q.get("question", "")).strip()
        answer_raw = str(q.get("answer", "")).strip()
        topic = str(q.get("topic", "")).strip() or "unspecified"

        item: Dict[str, Any] = {
            "type": q_type,
            "topic": topic,
            "question": question_text,
            "answer": answer_raw,
        }

        if q_type == "mcq":
            opts = q.get("options") or []
            opts = [str(o).strip() for o in opts if str(o).strip()]
            item["options"] = opts[:6]

        normalized.append(item)

    return normalized


#  QUESTION GENERATION 

def generate_questions(
    pdf_text: str,
    n_questions: int,
    topic_hint: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Generate n_questions from the whole PDF text.
    Questions are *only* based on the provided content.
    Optionally focus on a topic (e.g. "SQL", "relational algebra").
    """
    if not pdf_text or not pdf_text.strip():
        raise ValueError("No PDF text found. Upload and process PDFs first.")

    context = _build_context(pdf_text, MAX_CONTEXT_CHARS)

    topic_instruction = ""
    if topic_hint:
        topic_instruction = f"""
TOPIC FOCUS:
- The student explicitly requested questions about: "{topic_hint}".
- At least 70% of your questions must focus on this topic or closely related subtopics.
- Still, everything must be grounded in the course material below.
"""

    prompt = f"""
You are an expert quiz generator for a university-level course.

GOAL:
- Generate exactly {n_questions} questions.
- Use a mix of:
  - "mcq" (multiple choice)
  - "short" (short answer)
  - "blank" (fill in the blank)
- FIRST, scan the course material to identify 3–8 DISTINCT key topics.
- Distribute the questions across these topics. Do NOT put every question on the exact same tiny concept if other topics exist.
 
CONTENT RULES:
- Use ONLY information from the course material below.
- Do NOT invent completely new topics that are not present.
- If the material covers ER diagrams, relational algebra, SQL, etc., your quiz MUST mix across several of these, not just one.

{topic_instruction}

STRICT OUTPUT RULES:
- Output ONLY a valid JSON array.
- NO markdown, NO backticks, NO commentary.
- Use this schema for every item:

[
  {{
    "type": "mcq" | "short" | "blank",
    "topic": "short name of the concept or area (e.g., 'ER diagrams', 'relational algebra division', 'SQL joins')",
    "question": "text of the question",
    "options": ["full option text 1", "full option text 2", "full option text 3", "full option text 4"],
    "answer": "exactly one of the option texts OR the correct short/fill-in answer"
  }},
  ...
]

IMPORTANT:
- For "mcq":
  - "options" must contain full answer texts (e.g., "Model address as an entity with a 1:1 relationship to Employee"), NOT just "A", "B", "C", "D".
  - "answer" must be copied EXACTLY from one of the strings in "options".
- For "short" and "blank":
  - "answer" should be a concise text answer (word, phrase, or 1–2 sentences).

COURSE MATERIAL:
\"\"\" 
{context}
\"\"\" 
"""

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.25,
    )
    raw = resp.choices[0].message.content
    raw_list = _safe_json_from_llm(raw)
    return _normalize_questions(raw_list, n_questions)


def generate_followup_questions(
    pdf_text: str,
    prev_questions: List[Dict[str, Any]],
    prev_answers: List[Any],
    n_questions: int,
    topic_hint: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Generate new questions focused on concepts the student got wrong.

    - Uses the 'topic' field to actually target weak concepts.
    - If everything was correct or we lack enough info, falls back to generate_questions.
    """
    if not pdf_text or not pdf_text.strip():
        raise ValueError("No PDF text found. Upload and process PDFs first.")

    if not prev_questions or not prev_answers:
        return generate_questions(pdf_text, n_questions, topic_hint=topic_hint)

    missed_items = []
    for q, a in zip(prev_questions, prev_answers):
        correct_ans = str(q.get("answer", "")).strip().lower()
        student_ans = str(a or "").strip().lower()
        if not correct_ans:
            continue
        if student_ans != correct_ans:
            missed_items.append(
                {
                    "type": q.get("type", "mcq"),
                    "topic": q.get("topic", "unspecified"),
                    "question": q.get("question", ""),
                    "answer": q.get("answer", ""),
                }
            )

    if not missed_items:
        # Student got everything right → new general quiz
        return generate_questions(pdf_text, n_questions, topic_hint=topic_hint)

    missed_block = json.dumps(missed_items, ensure_ascii=False, indent=2)
    weak_topics = sorted({m.get("topic", "unspecified") for m in missed_items if m.get("topic")})
    topics_str = ", ".join(weak_topics) if weak_topics else "unspecified topics"
    context = _build_context(pdf_text, MAX_CONTEXT_CHARS)

    topic_instruction = ""
    if topic_hint:
        topic_instruction = f"""
The student also explicitly requested a focus on: "{topic_hint}".
"""

    prompt = f"""
You are an expert tutor generating a FOLLOW-UP quiz.

The student previously missed these questions (JSON list):
{missed_block}

Your job:
- Identify the underlying concepts of these missed questions.
- Focus especially on these topics: {topics_str}.
{topic_instruction}
- Generate exactly {n_questions} NEW questions that mainly target these weak concepts.
- Use ONLY information from the original course material below.
- Do NOT reuse the same questions, and do NOT copy the wording from earlier questions. Make new but related questions.

STRICT OUTPUT RULES:
- Output ONLY a valid JSON array.
- NO markdown, NO backticks, NO commentary.
- Use the SAME schema as before:

[
  {{
    "type": "mcq" | "short" | "blank",
    "topic": "short name of the concept or area",
    "question": "text of the question",
    "options": ["full option text 1", "full option text 2", "full option text 3", "full option text 4"],
    "answer": "exactly one of the option texts OR the correct short/fill-in answer"
  }},
  ...
]

COURSE MATERIAL:
\"\"\" 
{context}
\"\"\" 
"""

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    raw = resp.choices[0].message.content
    raw_list = _safe_json_from_llm(raw)
    return _normalize_questions(raw_list, n_questions)


#  GRADING & FEEDBACK 

def summarize_performance(
    questions: List[Dict[str, Any]],
    answers: List[Any],
    pdf_text: str,
) -> Tuple[int, int, str]:
    """
    Compare student answers vs correct answers.
    Returns (correct_count, total, explanation_string).
    Explanation is grounded in the original material and
    explicitly talks about 'topics' where the student is weak.
    """
    total = len(questions or [])
    if not questions or not answers:
        return 0, total, "You haven't answered any questions yet."

    correct = 0
    missed_qs_texts = []
    missed_topics = []

    for q, a in zip(questions, answers):
        q_type = q.get("type", "mcq")
        correct_ans_raw = str(q.get("answer", "")).strip()
        student_ans_raw = str(a or "").strip()

        correct_ans = correct_ans_raw.lower()
        student_ans = student_ans_raw.lower()

        if q_type == "mcq" and q.get("options"):
            opts = [str(o).strip() for o in q["options"]]
            letter_to_idx = {"a": 0, "b": 1, "c": 2, "d": 3}

            # Map correct answer letter/index to text if needed
            if correct_ans in letter_to_idx and letter_to_idx[correct_ans] < len(opts):
                correct_ans = opts[letter_to_idx[correct_ans]].lower()
            elif correct_ans.isdigit():
                idx = int(correct_ans) - 1
                if 0 <= idx < len(opts):
                    correct_ans = opts[idx].lower()

        if correct_ans and student_ans == correct_ans:
            correct += 1
        else:
            missed_qs_texts.append(q.get("question", ""))
            missed_topics.append(q.get("topic", "unspecified"))

    if not missed_qs_texts:
        return correct, total, (
            "Great job! You answered everything correctly. "
            "You seem comfortable with all the tested concepts."
        )

    missed_block = "\n".join(f"- {t}" for t in missed_qs_texts)
    weak_topics = sorted({t for t in missed_topics if t})
    topics_str = ", ".join(weak_topics) if weak_topics else "unspecified topics"

    context = _build_context(pdf_text or "", MAX_CONTEXT_CHARS)

    prompt = f"""
You are a tutor AI.

The student got the following questions WRONG:
{missed_block}

These questions came from topics: {topics_str}.

Based ONLY on the underlying concepts that appear in the course material below, do the following:
1. Identify 2–4 key topics the student is weak in (use the topic names where possible).
2. Explain each concept clearly and in detail, but in concise paragraphs.
3. Suggest what they should review or practice next, referring back to the ideas in the material.

COURSE MATERIAL:
\"\"\" 
{context}
\"\"\" 
"""

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4,
    )
    explanation = resp.choices[0].message.content.strip()

    return correct, total, explanation


#  GENERAL CHAT 

def tutor_answer(pdf_text: str, user_message: str, last_feedback: Optional[str] = None) -> str:
    """
    General chat-style explanation about the uploaded PDFs and/or previous feedback.
    This is what powers the conversational "chatbot" feel.
    """
    context = _build_context(pdf_text or "", MAX_CONTEXT_CHARS)

    prompt = f"""
You are a helpful, friendly course tutor.

Use ONLY the course material below as your main source.
If something is not clearly in the material, say that it isn't covered instead of making things up.

COURSE MATERIAL:
\"\"\" 
{context}
\"\"\" 

PREVIOUS FEEDBACK (may be empty):
\"\"\" 
{last_feedback or ""} 
\"\"\" 

Student message:
\"\"\" 
{user_message}
\"\"\" 

Now respond directly to the student in a clear, conversational way.
- If they ask to "explain concepts I got wrong", reference the likely weak topics and explain them.
- If they ask for "more questions" or "harder questions", you may suggest using the quiz buttons, but don't generate a full new quiz here; instead give a brief explanation or hints.
- Keep answers focused and avoid repeating the same long explanation word-for-word.
"""

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.5,
    )
    return resp.choices[0].message.content.strip()
