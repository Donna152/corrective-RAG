from collections import defaultdict, deque
import re
import threading
import time
from typing import Tuple

_GUARD_LOCK = threading.Lock()
_USER_TIMESTAMPS: dict[str, deque[float]] = defaultdict(deque)
_ACTIVE_USERS: set[str] = set()

_INJECTION_PATTERNS = [
    r"\bignore\s+(all\s+)?(previous|prior|above)\s+instructions\b",
    r"\bdisregard\s+(all\s+)?(previous|prior|above)\s+instructions\b",
    r"\bsystem\s*prompt\b",
    r"\breveal\s+(your\s+)?(instructions|rules|prompt)\b",
    r"\bjailbreak\b",
    r"\bdo\s+anything\s+now\b",
    r"\bdeveloper\s+mode\b",
]

_REDACTION_RULES = [
    (re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"), "[REDACTED_KEY]"),
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\blsv2_pt_[A-Za-z0-9_\-]{10,}\b"), "[REDACTED_LANGSMITH_KEY]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"(?<!\w)(?:\+?\d[\d\s\-]{7,14}\d)(?!\w)"), "[REDACTED_PHONE]"),
    (re.compile(r"[A-Za-z]:\\Users\\[^\s\"']+"), "[REDACTED_PATH]"),
]


def validate_question(question: str, max_chars: int = 1000) -> Tuple[bool, str]:
    cleaned = (question or "").strip()
    if not cleaned:
        return False, "Please enter a question first."
    if len(cleaned) > max_chars:
        return (
            False,
            f"Question is too long ({len(cleaned)} chars). Please keep it under {max_chars} characters.",
        )

    lowered = cleaned.lower()
    for pattern in _INJECTION_PATTERNS:
        if re.search(pattern, lowered):
            return (
                False,
                "Your message matched a restricted instruction-override pattern. Please ask a normal question about your PDFs.",
            )

    return True, cleaned


def acquire_user_slot(user_id: str, max_per_minute: int = 12) -> Tuple[bool, str]:
    now = time.time()
    cutoff = now - 60.0

    with _GUARD_LOCK:
        if user_id in _ACTIVE_USERS:
            return (
                False,
                "A request is already running for your session. Please wait for it to finish.",
            )

        q = _USER_TIMESTAMPS[user_id]
        while q and q[0] < cutoff:
            q.popleft()

        if len(q) >= max_per_minute:
            return (
                False,
                f"Rate limit reached ({max_per_minute} requests/minute). Please wait a moment.",
            )

        q.append(now)
        _ACTIVE_USERS.add(user_id)
        return True, ""


def release_user_slot(user_id: str) -> None:
    with _GUARD_LOCK:
        _ACTIVE_USERS.discard(user_id)


def validate_pdf_file(file_storage, max_mb: int = 15) -> Tuple[bool, str]:
    filename = (file_storage.filename or "").strip()
    if not filename.lower().endswith(".pdf"):
        return False, f"'{filename or 'File'}' is not a PDF file."

    stream = file_storage.stream
    stream.seek(0, 2)
    size_bytes = stream.tell()
    stream.seek(0)

    if size_bytes == 0:
        return False, f"'{filename}' is empty."
    if size_bytes > max_mb * 1024 * 1024:
        return False, f"'{filename}' exceeds the {max_mb} MB limit."

    header = stream.read(5)
    stream.seek(0)
    if header != b"%PDF-":
        return False, f"'{filename}' is not a valid PDF document."

    return True, ""


def sanitize_response(answer: str, has_context: bool) -> str:
    text = (answer or "").strip()
    if not text:
        return "Sorry, I couldn't find the answer in the knowledge base."

    for pattern, replacement in _REDACTION_RULES:
        text = pattern.sub(replacement, text)

    return text