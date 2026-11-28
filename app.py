import os
import uuid
from flask import Flask, redirect, render_template, request, session, url_for
from werkzeug.utils import secure_filename
import config
from graph import create_rag_app
from guardrails import (
    acquire_user_slot,
    release_user_slot,
    sanitize_response,
    validate_pdf_file,
    validate_question,
)

app = Flask(__name__)
app.secret_key = config.FLASK_SECRET_KEY

os.makedirs(config.DEFAULT_PDF_DIR, exist_ok=True)
os.makedirs(config.FAISS_DIR, exist_ok=True)

USER_APPS = {}
USER_CHATS = {}


def get_user_id():
    if "user_id" not in session:
        session["user_id"] = str(uuid.uuid4())
    return session["user_id"]


@app.route("/")
def home():
    get_user_id()
    return render_template("home.html")


@app.route("/pdf_chat", methods=["GET", "POST"])
def pdf_chat():
    get_user_id()
    return render_template("pdf_chat.html")


@app.route("/process", methods=["POST"])
def process_documents():
    user_id = get_user_id()
    history = USER_CHATS.setdefault(user_id, [])
    files = request.files.getlist("pdf_docs")

    user_pdf_dir = os.path.join(config.DEFAULT_PDF_DIR, user_id)
    user_FAISS_DIR = os.path.join(config.FAISS_DIR, user_id)
    os.makedirs(user_pdf_dir, exist_ok=True)

    saved_count = 0
    for f in files:
        if f and f.filename:
            ok, err_msg = validate_pdf_file(f, max_mb=config.MAX_PDF_MB)
            if not ok:
                history.append(("assistant", err_msg))
                return redirect(url_for("chat"))
            f.save(os.path.join(user_pdf_dir, secure_filename(f.filename)))
            saved_count += 1

    if saved_count == 0:
        history.append(("assistant", "Please upload at least one valid PDF file."))
        return redirect(url_for("chat"))

    USER_APPS[user_id] = create_rag_app(
        pdf_dir=user_pdf_dir, FAISS_DIR=user_FAISS_DIR, rebuild=True
    )
    USER_CHATS[user_id] = []
    return redirect(url_for("chat"))


@app.route("/chat", methods=["GET", "POST"])
def chat():
    user_id = get_user_id()
    user_FAISS_DIR = os.path.join(config.FAISS_DIR, user_id)

    if user_id not in USER_APPS:
        if os.path.exists(user_FAISS_DIR):
            USER_APPS[user_id] = create_rag_app(FAISS_DIR=user_FAISS_DIR)
            USER_CHATS.setdefault(user_id, [])
        else:
            return redirect(url_for("pdf_chat"))

    history = USER_CHATS.setdefault(user_id, [])

    if request.method == "POST":
        raw_question = request.form.get("user_question") or ""
        ok, checked_question = validate_question(
            raw_question, max_chars=config.MAX_QUESTION_CHARS
        )
        if not ok:
            history.append(("assistant", checked_question))
            return redirect(url_for("chat"))

        allowed, limit_msg = acquire_user_slot(
            user_id, max_per_minute=config.MAX_REQUESTS_PER_MINUTE
        )
        if not allowed:
            history.append(("assistant", limit_msg))
            return redirect(url_for("chat"))

        try:
            result = USER_APPS[user_id].invoke(
                {
                    "question": checked_question,
                    "search_query": checked_question,
                    "documents": [],
                    "answer": "",
                    "retries": 0,
                },
                config={
                    "run_name": "corrective_rag_turn",
                    "metadata": {
                        "user_id": user_id,
                        "model": config.LLM_MODEL,
                        "top_k": config.TOP_K,
                    },
                },
            )
            has_ctx = bool(result.get("documents"))
            clean_answer = sanitize_response(
                result.get("answer", ""), has_context=has_ctx
            )
            history.append(("user", checked_question))
            history.append(("assistant", clean_answer))
        finally:
            release_user_slot(user_id)

        return redirect(url_for("chat"))

    return render_template("chat.html", history=history)


if __name__ == "__main__":
    app.run(port=config.PORT, debug=True)