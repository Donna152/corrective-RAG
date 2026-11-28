# Self-Corrective RAG — Chat with your PDFs

A Flask web app that lets you upload PDFs and ask questions about them. Under the hood it runs a **self-corrective Retrieval-Augmented Generation (RAG)** pipeline built with **LangGraph**: it retrieves chunks from a FAISS index, uses an LLM to grade whether they actually answer the question, rewrites the search query when they don't, and only then generates a cited answer.

Everything runs locally: the LLM is served by **Ollama** (`qwen2.5:7b` by default) and embeddings come from **sentence-transformers**.

---

## Features

- **Upload & chat** with one or more PDFs through a simple web UI
- **Self-correction loop**: grade retrieved chunks → rewrite the query → retrieve again
- **Cited answers** with the source file and page number
- **Per-user isolation**: each browser session gets its own uploads folder and FAISS index
- **Persistent index**: FAISS is saved to disk and reloaded instead of being rebuilt every time
- **Guardrails**: PDF validation, question length and prompt-injection checks, per-user rate limiting, and redaction of keys/emails/phone numbers in answers
- **Observability** (optional): every turn is traced in **LangSmith**

---

## Architecture

![System architecture](Images\diagrams\architecture.png)

| Component | File | Role |
| --- | --- | --- |
| Web app | `app.py` | Flask routes (`/`, `/pdf_chat`, `/process`, `/chat`), session handling, chat history |
| Guardrails | `guardrails.py` | Validates PDFs and questions, rate-limits users, sanitizes answers |
| Ingestion | `ingest.py` | Loads PDFs, splits them into chunks, embeds them and saves a FAISS index |
| RAG graph | `graph.py` | The LangGraph state machine (retrieve → grade → decide → generate) |
| Config | `config.py` | Reads all settings from your `.env` file |

## The self-corrective graph

![LangGraph flow](Images\diagrams\graph-flow.png)

1. **retrieve** fetches the top-k chunks from FAISS. For metadata questions (authors, title...) it also adds the first pages of the document.
2. **grade_documents** asks the LLM which chunks actually answer the question.
3. **decide_next** routes the flow:
   - relevant chunks found → **generate** a cited answer
   - nothing relevant and retries left → **rewrite_query** and loop back to retrieve
   - nothing relevant and no retries left → **give_up** with a polite fallback message

---

## Observations from LangSmith

Each chat turn is traced in LangSmith as a `corrective_rag_turn` run in the `self-corrective-rag` project. The dashboard for the last 7 days showed:

| Metric | Value | What it tells us |
| --- | --- | --- |
| Traces | 1 succeeded, 0 failed | The pipeline ran end to end without errors |
| Latency (P50 / P99) | 57.7 s / 57.7 s | One turn takes about a minute on a local CPU; both values come from a single trace |
| Model calls | 2 × `qwen2.5:7b` | One call to grade the chunks and one to generate the answer |
| Cost | $0.00 | Everything runs locally through Ollama, so there are no API costs |
| Tool calls | None | The graph calls the LLM directly; it does not use LangChain tools |
| Online evaluators | None set up | Answer quality is not yet measured automatically |

Key takeaways:

- **The self-correction loop did not run.** With only 2 LLM calls (grade + generate), the grader accepted the retrieved chunks on the first pass, so `rewrite_query` was never needed.
- **Latency is the main bottleneck.** Almost all of the ~58 seconds is spent in the two local LLM calls, not in retrieval.
- **The sample is too small for conclusions.** P50 and P99 are identical because only one trace was recorded; more questions are needed to see a real latency spread.

---

## Project structure

```
.
├── app.py              # Flask web app (routes, sessions, chat history)
├── config.py           # Settings loaded from .env
├── graph.py            # LangGraph self-corrective RAG
├── guardrails.py       # Input/output safety checks
├── ingest.py           # PDF loading, chunking, FAISS index
├── templates/          # HTML pages (home, pdf_chat, chat)
├── static/             # Static assets
├── Images/
│   ├── diagram/        # System architecture and LangGraph flow diagrams
│   └── results/        # Screenshots of the system in action
├── requirements.txt    # Python dependencies
├── .env.example        # Template for your own .env file
├── .gitignore
└── README.md
```

Uploaded PDFs (`static/uploads/<user_id>`) and FAISS indexes (`data/indexes/<user_id>`) are created automatically when you run the app.

---

## Requirements

- **Python 3.10+**
- **[Ollama](https://ollama.com/download)** installed and running
- About 5 GB of free disk space for the `qwen2.5:7b` model

Python packages (from `requirements.txt`):

```
flask
python-dotenv
langchain-core
langchain-community
langchain-text-splitters
langchain-huggingface
langchain-ollama
langgraph
langsmith
faiss-cpu
pypdf
sentence-transformers
```

---

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/<your-username>/self-corrective-rag.git
cd self-corrective-rag
```

**2. Create and activate a virtual environment**

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

**3. Install the dependencies**

```bash
pip install -r requirements.txt
```

**4. Pull the LLM with Ollama**

```bash
ollama pull qwen2.5:7b
```

Make sure Ollama is running (it usually starts automatically; otherwise run `ollama serve`).

---

## Configuration: create your own `.env`

The app reads its API keys and settings from a `.env` file in the project root. **This file is not in the repository. You must create your own.**

Copy the template and fill in your values:

```bash
# Windows
copy .env.example .env

# macOS / Linux
cp .env.example .env
```

Example `.env`:

```env
# --- API keys ---
HF_TOKEN=your_huggingface_token            # optional for public embedding models
LANGSMITH_API_KEY=your_langsmith_api_key   # only needed if tracing is on

# --- Models ---
OLLAMA_HOST=http://127.0.0.1:11434
LLM_MODEL=qwen2.5:7b
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# --- Storage ---
DEFAULT_PDF_DIR=static/uploads
FAISS_DIR=data/indexes

# --- Retrieval ---
CHUNK_SIZE=1000
CHUNK_OVERLAP=150
TOP_K=3
MAX_RETRIES=1

# --- Web app & guardrails ---
PORT=5000
FLASK_SECRET_KEY=change-me-to-a-long-random-string
MAX_QUESTION_CHARS=1000
MAX_PDF_MB=15
MAX_REQUESTS_PER_MINUTE=12

# --- LangSmith tracing (optional) ---
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=self-corrective-rag
```

| Variable | Default | Description |
| --- | --- | --- |
| `HF_TOKEN` | – | Hugging Face token (optional for public models) |
| `LANGSMITH_API_KEY` | – | LangSmith key, required only when `LANGSMITH_TRACING=true` |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Where Ollama is running |
| `LLM_MODEL` | `qwen2.5:7b` | Ollama model used for grading, rewriting and answering |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformers model for embeddings |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | How PDFs are split into chunks |
| `TOP_K` | `3` | Number of chunks retrieved per query |
| `MAX_RETRIES` | `1` | How many times the query can be rewritten before giving up |
| `FLASK_SECRET_KEY` | `dev-secret-key` | Signs session cookies. **Change it.** |
| `MAX_PDF_MB` | `15` | Maximum size of an uploaded PDF |
| `MAX_REQUESTS_PER_MINUTE` | `12` | Per-user rate limit |

> ⚠️ Never commit your `.env` file. Make sure `.env` is listed in your `.gitignore`.

To generate a strong secret key:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

---

## Running the project

With your virtual environment activated and Ollama running:

```bash
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

1. Go to **Upload PDFs** and upload one or more PDF files.
2. Wait for the index to be built (the first run also downloads the embedding model).
3. Ask questions in the **Chat** page.

> The first answer can take a while (about 1 minute on a laptop CPU, as measured in LangSmith), since a 7B model runs locally for grading, rewriting and generation.

---

## Notes and limitations

- Chat history and loaded graphs are kept **in memory**, so they reset when the server restarts. The FAISS indexes stay on disk.
- Loading a FAISS index uses `allow_dangerous_deserialization=True`. Only load indexes that this app created.

---

## Recommendations

**Make the self-correction actually trigger**

- In `grade_documents`, the fallback `relevant = [docs[0]]` keeps the top chunk even when the grader rejects everything. Because of it, `decide_next` almost always routes to `generate` and the rewrite loop rarely runs. Remove the fallback, or apply it only after the retries are used up.
- Ask the grader for structured output (for example a Pydantic model with the relevant indices) instead of parsing free text with regex. It is more reliable with a 7B model.

**Reduce latency**

- Try a smaller model for grading (for example `qwen2.5:3b`) and keep `qwen2.5:7b` for the final answer.
- Keep the model loaded in memory between requests with Ollama's `keep_alive` option, so it isn't reloaded on every turn.
- Stream the answer to the browser so users see text appear instead of waiting a full minute.

**Measure quality, not just speed**

- Build a small test set of questions with known answers and add LangSmith online evaluators (relevance, faithfulness to the context).
- Log which route each turn took (generate, rewrite or give up) as trace metadata, so you can see how often the correction loop fires.

**Prepare for real users**

- Chat history and loaded graphs live in Python dictionaries, so they disappear on restart and grow without limit. Store them in SQLite or Redis.
- Replace `app.run(debug=True)` with a production server such as `waitress` (Windows) or `gunicorn` (Linux).
- Set a strong `FLASK_SECRET_KEY`; the default `dev-secret-key` is not safe.
- Pin package versions in `requirements.txt` (`pip freeze > requirements.txt`) so the project installs the same way for everyone.
- Add a few `pytest` tests for `decide_next` and the guardrails, which are pure functions and easy to test.

---

## Tech stack

Flask · LangGraph · LangChain · FAISS · Ollama (Qwen 2.5 7B) · sentence-transformers · LangSmith
