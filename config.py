import os
from dotenv import load_dotenv

load_dotenv(override=True)

HF_TOKEN = os.getenv("HF_TOKEN", "").strip().strip("'\"")
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = HF_TOKEN

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b").strip()
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
).strip()

DEFAULT_PDF_DIR = os.getenv("DEFAULT_PDF_DIR", "static/uploads").strip()
FAISS_DIR = os.getenv("FAISS_DIR", "data/indexes").strip()

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "3"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "1"))
PORT = int(os.getenv("PORT", "5000"))

FLASK_SECRET_KEY = os.getenv("FLASK_SECRET_KEY", "dev-secret-key")
MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "1000"))
MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "15"))
MAX_REQUESTS_PER_MINUTE = int(os.getenv("MAX_REQUESTS_PER_MINUTE", "12"))

LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "false").strip().lower()
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "corrective-rag").strip()