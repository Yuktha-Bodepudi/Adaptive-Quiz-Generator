# app.py
import re
import streamlit as st

from quiz_utils import (
    extract_text,
    generate_questions,
    generate_followup_questions,
    summarize_performance,
    tutor_answer,
)

st.set_page_config(page_title="📚 Adaptive Quiz Tutor", layout="wide")

st.title("📚 AI-Based Adaptive Quiz Generator")
st.markdown(
    "Upload your PDFs, ask me to **generate a quiz**, answer the questions, "
    "and then request **more questions on your weak concepts**."
)

#SESSION STATE  

if "pdf_text" not in st.session_state:
    st.session_state.pdf_text = ""

if "questions" not in st.session_state:
    st.session_state.questions = []

if "answers" not in st.session_state:
    st.session_state.answers = []

if "last_feedback" not in st.session_state:
    st.session_state.last_feedback = ""

if "chat_history" not in st.session_state:
    # start with a friendly system message
    st.session_state.chat_history = [
        {
            "role": "assistant",
            "content": (
                "I've not loaded any PDFs yet. Upload some course PDFs in the sidebar\n"
                "and click **Load / Update Course Material**, then say:\n\n"
                "- `generate a quiz of 5 questions`\n"
                "- `generate SQL quiz questions`\n"
                "- `generate more questions on the concepts I'm weak in`"
            ),
        }
    ]


#  SIDEBAR: UPLOAD PDFs 

st.sidebar.header("📄 Course Material")

uploaded_files = st.sidebar.file_uploader(
    "Upload one or more PDF files", type="pdf", accept_multiple_files=True
)

if st.sidebar.button("⚙️ Load / Update Course Material"):
    if not uploaded_files:
        st.sidebar.warning("Please upload at least one PDF.")
    else:
        st.session_state.pdf_text = extract_text(uploaded_files)
        st.session_state.questions = []
        st.session_state.answers = []
        st.session_state.last_feedback = ""
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": (
                    "I've processed your PDFs ✅.\n\n"
                    "Now you can ask things like:\n"
                    "- `generate a quiz of 5 questions`\n"
                    "- `generate SQL quiz questions`\n"
                    "- `generate more questions on the concepts I'm weak in`\n"
                    "- `explain ER diagrams`\n"
                ),
            }
        ]


# CHAT AREA 

st.subheader("💬 Chat with your tutor")

for msg in st.session_state.chat_history:
    with st.chat_message("assistant" if msg["role"] == "assistant" else "user"):
        st.markdown(msg["content"])

user_msg = st.chat_input(
    "Ask: 'generate a quiz of 5 questions', 'generate SQL quiz questions', "
    "or 'explain the concepts I got wrong'..."
)

def _infer_num_questions(text: str, default: int = 5) -> int:
    m = re.search(r"(\d+)", text)
    if not m:
        return default
    try:
        n = int(m.group(1))
        return max(1, min(n, 20))  # clamp 1..20
    except ValueError:
        return default


def _infer_topic_hint(message: str) -> str | None:
    """
    Infer a free-form topic hint from the user's message.

    This is DOMAIN-AGNOSTIC:
    - It does NOT hardcode SQL / ER / databases.
    - It just tries to pull out whatever topic the user mentioned.
    - If it can't find anything clear, it returns None and the quiz generator
      will use all topics from the PDFs.

    Examples:
      "generate sql quiz questions"        -> "sql"
      "quiz on dynamic programming"        -> "dynamic programming"
      "questions about probability rules"  -> "probability rules"
      "more questions for normalization"   -> "normalization"
    """
    if not message:
        return None

    text = message.strip()
    lower = text.lower()

    topic: str | None = None

    # 1) Patterns like: "quiz on X", "questions about X", "questions on X"
    m = re.search(
        r"(?:quiz|quizzes|questions?)\s+(?:on|about|for)\s+(.+)",
        lower
    )
    if m:
        topic = m.group(1)

    # 2) Patterns like: "generate X quiz questions", "give X questions"
    if topic is None:
        m2 = re.search(
            r"(?:generate|give|create|make)\s+(.+?)\s+(?:quiz|quizzes|questions?)",
            lower
        )
        if m2:
            topic = m2.group(1)

    # 3) If still nothing: use the last few content words as a fuzzy topic
    if topic is None:
        tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9_-]*", lower)
        # if it's too short or super generic, don't force a topic
        if len(tokens) <= 2:
            return None
        # take last 2–4 tokens as a rough "topic phrase"
        topic_tokens = tokens[-4:]
        topic = " ".join(topic_tokens)

    topic = topic.strip(" .!?,")

    return topic or None


if user_msg:
    st.session_state.chat_history.append({"role": "user", "content": user_msg})

    if not st.session_state.pdf_text.strip():
        reply = "Please upload PDFs and click **Load / Update Course Material** first."
        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        st.experimental_rerun()

    lower_msg = user_msg.lower()
    wants_quiz = ("generate" in lower_msg or "give me" in lower_msg) and (
        "quiz" in lower_msg or "question" in lower_msg or "questions" in lower_msg
    )
    wants_followup = any(
        phrase in lower_msg
        for phrase in [
            "weak in",
            "got wrong",
            "i got wrong",
            "more questions on the concepts",
            "more questions on my weak",
        ]
    )

    topic_hint = _infer_topic_hint(lower_msg)
    num_q = _infer_num_questions(lower_msg, default=5)

    if wants_quiz:
        # QUIZ GENERATION PATH
        try:
            if wants_followup and st.session_state.questions and st.session_state.answers:
                new_qs = generate_followup_questions(
                    st.session_state.pdf_text,
                    st.session_state.questions,
                    st.session_state.answers,
                    n_questions=num_q,
                    topic_hint=topic_hint,
                )
                prefix = "Here is a new follow-up quiz"
            else:
                new_qs = generate_questions(
                    st.session_state.pdf_text,
                    n_questions=num_q,
                    topic_hint=topic_hint,
                )
                prefix = "Here is a new quiz"

            st.session_state.questions = new_qs
            st.session_state.answers = [""] * len(new_qs)
            st.session_state.last_feedback = ""

            if topic_hint:
                reply = (
                    f"{prefix} with {len(new_qs)} questions "
                    f"focused on **{topic_hint}**. Scroll down to the 📝 Quiz section to answer."
                )
            else:
                reply = (
                    f"{prefix} with {len(new_qs)} questions. "
                    "Scroll down to the 📝 Quiz section to answer."
                )

        except Exception as e:
            reply = f"Sorry, I couldn't generate the quiz due to an error: `{e}`"

        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        st.experimental_rerun()
    else:
        # GENERAL TUTOR CHAT
        reply = tutor_answer(
            st.session_state.pdf_text,
            user_msg,
            st.session_state.last_feedback or None,
        )
        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        st.experimental_rerun()


#  QUIZ SECTION 

st.subheader("📝 Quiz")

questions = st.session_state.questions
answers_state = st.session_state.answers

if not questions:
    st.info(
        "No quiz yet. In the chat above, try: `generate a quiz of 5 questions` "
        "or `generate SQL quiz questions`."
    )
else:
    current_answers: list[str] = []

    for i, q in enumerate(questions):
        st.markdown(f"**Q{i+1}. {q['question']}**")
        q_type = q.get("type", "mcq")
        key = f"q_{i}"

        if q_type == "mcq" and q.get("options"):
            # default selection: previously chosen answer or first option
            prev_ans = answers_state[i] if i < len(answers_state) else ""
            options = q["options"]
            if prev_ans in options:
                default_index = options.index(prev_ans)
            else:
                default_index = 0

            ans = st.radio(
                "Choose one:",
                options,
                index=default_index,
                key=key,
            )
        else:
            prev_ans = answers_state[i] if i < len(answers_state) else ""
            ans = st.text_input("Your answer:", value=prev_ans, key=key)

        current_answers.append(ans)

    if st.button("✅ Submit Answers"):
        st.session_state.answers = current_answers
        correct, total, feedback = summarize_performance(
            st.session_state.questions,
            current_answers,
            st.session_state.pdf_text,
        )
        st.session_state.last_feedback = feedback

        st.success(f"Score: {correct}/{total}")
        st.info("📌 Concepts to review:\n\n" + feedback)

        # Also drop this into chat so the tutor can reference it later
        summary_msg = (
            f"You scored **{correct}/{total}**.\n\n"
            f"Here's what you should review:\n\n{feedback}"
        )
        st.session_state.chat_history.append(
            {"role": "assistant", "content": summary_msg}
        )
        st.experimental_rerun()
