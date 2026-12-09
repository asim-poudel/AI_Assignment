# RAG Interview Assistant

This is a FastAPI backend with two parts:

- **Document ingestion:** upload a PDF or text file. The service pulls out the text, splits it into chunks, embeds the chunks, and stores the vectors in Qdrant. File metadata goes into SQLite.
- **Conversational RAG:** a chat endpoint that answers questions from the uploaded documents, remembers the conversation in Redis, and can book an interview. While booking, it collects your name, email, date and time over as many messages as it takes.

I wrote the RAG pipeline by hand instead of using LangChain, so there is no `RetrievalQAChain` anywhere, and no FAISS or Chroma either. Every step is a plain function or class you can read and test on its own.

## How a chat message is handled

1. Load the last few turns for the session from Redis, plus any half-finished booking.
2. Make one call to Gemini that returns JSON with three things:
   - **intent:** is this a document question, a booking request, a cancellation, or small talk?
   - **a standalone version of the question:** follow-ups like *"how many days is that?"* get rewritten using the history, e.g. *"how many days of paid vacation per year?"*. This is what makes multi-turn questions work.
   - **booking details** found in the message, if any.
3. Then, depending on the intent:
   - **Document question:** embed the rewritten question, fetch the top matches from Qdrant, and ask Gemini to answer *only* from those passages, citing them as [1], [2] and so on.
   - **Booking:** check each detail (valid email, a date that isn't in the past, a real time), save progress in Redis, and ask for whatever is still missing. Once all four are in, save the booking to the database. A slot can only be booked once.
   - **Cancel:** throw away the half-finished booking.
   - **Small talk:** a short friendly reply.
4. Save the user's message and the reply to Redis.

If someone asks a document question in the middle of booking, they get the answer plus a reminder of the details still needed. Nothing they've entered is lost.

I chose one combined call over separate classify, rewrite and extract calls mainly to save latency: it's one round-trip per message instead of three.

## Chunking

You choose the strategy per upload with the `chunk_strategy` form field:

- **`fixed`:** plain windows of `CHUNK_SIZE` characters with `CHUNK_OVERLAP` overlap. Simple and predictable, but it can cut a sentence in half.
- **`recursive`** (the default): tries to split on paragraphs first, then lines, then sentences, then words, and only cuts mid-word as a last resort. The pieces are then packed into chunks up to the size limit, again with overlap. The chunks follow the document's structure, which usually gives better search results.

## Stack

- **FastAPI** and **Pydantic v2**
- **Qdrant** for the vectors (cosine similarity, filtered by `document_id`)
- **SQLite** through async SQLAlchemy for metadata and bookings. Change `DATABASE_URL` to use Postgres instead.
- **Redis** for chat history (a capped list with a 24 h sliding expiry) and for half-finished bookings
- **fastembed** with `BAAI/bge-small-en-v1.5` for embeddings. It runs locally on ONNX, so there's no extra API key and no PyTorch, and the Docker image stays small.
- **Gemini** (`gemini-3.6-flash` by default) through the official `google-genai` SDK, using JSON-schema structured output. The LLM, the embedder and the vector store each sit behind a small interface, so any of them can be swapped or faked in tests.

## Project layout

```
app/
  main.py              app factory and startup/shutdown
  container.py         shared resources: Redis, Qdrant, DB engine, embedder, LLM
  core/                settings, logging, error types and handlers
  api/                 routes plus dependency wiring (deps.py)
  schemas/             request/response models and the LLM's JSON output shape
  services/
    text_extraction.py   PDF/TXT -> text
    chunking.py          the two chunkers
    embedding.py         fastembed wrapper
    vector_store.py      Qdrant wrapper
    llm.py               Gemini client
    prompts.py           every prompt in one place
    memory.py            Redis chat history and booking drafts
    ingestion_service.py upload pipeline
    rag_service.py       query router + retrieval + answer
    booking_service.py   collecting, validating and saving bookings
    chat_service.py      ties a chat turn together
  db/                  ORM models, session setup, repositories
tests/
```

## Getting it running

You need Docker, plus a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey). The key is only used by the chat endpoint; uploads work without it.

```bash
cp .env.example .env     # then put your key in GEMINI_API_KEY
docker compose up --build
```

The API runs at http://localhost:8000, and Swagger UI is at http://localhost:8000/docs.

`.env` is git-ignored, so your key stays on your machine.

To run the API outside Docker, for development:

```bash
docker compose up -d redis qdrant
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload
```

The first start downloads the embedding model, which is about 70 MB.

### Tests and checks

```bash
pytest                 # 27 tests
mypy app tests         # strict mode
ruff check . && ruff format --check .
```

The tests don't need Docker or an API key. They use Qdrant's in-memory mode, `fakeredis`, a word-hashing fake embedder, and a scripted fake LLM.

## Using the API

Upload a document:

```bash
curl -F "file=@handbook.pdf" -F "chunk_strategy=recursive" http://localhost:8000/api/v1/documents
```

```json
{"id": "3f0c…", "filename": "handbook.pdf", "file_type": "pdf", "size_bytes": 48211,
 "chunk_strategy": "recursive", "chunk_count": 37, "char_count": 25012,
 "created_at": "2026-12-09T10:00:00Z"}
```

Have a conversation. Reuse the same `session_id` across messages; leave it out and the server starts a new session and returns its id.

```bash
chat() {
  curl -s -X POST http://localhost:8000/api/v1/chat \
    -H "Content-Type: application/json" \
    -d "{\"session_id\": \"demo\", \"message\": \"$1\"}"
  echo
}

chat "What does the senior backend role pay?"
chat "And what skills does it need?"              # follow-up, resolved from history
chat "I'd like to book an interview, I'm Jane Doe"
chat "jane@example.com, next Tuesday at 3pm"
```

The last reply confirms the booking:

```json
{"session_id": "demo", "intent": "book_interview",
 "answer": "You're all set, Jane Doe! Your interview is booked for Tuesday, 15 December 2026 at 15:00. …",
 "booking": {"id": "…", "name": "Jane Doe", "email": "jane@example.com",
             "interview_date": "2026-12-15", "interview_time": "15:00:00", …},
 "pending_booking": null, "sources": []}
```

All endpoints:

| Method | Path | What it does |
|---|---|---|
| POST | `/api/v1/documents` | Upload and index a file (`file`, `chunk_strategy`) |
| GET | `/api/v1/documents` | List documents |
| GET | `/api/v1/documents/{id}` | One document's metadata |
| DELETE | `/api/v1/documents/{id}` | Delete a document and its vectors |
| POST | `/api/v1/chat` | Send a message (`session_id`, `message`, optional `document_ids`) |
| GET | `/api/v1/chat/{session_id}/history` | Conversation so far |
| DELETE | `/api/v1/chat/{session_id}` | Forget a session, including any half-finished booking |
| GET | `/api/v1/bookings` | List bookings |
| GET | `/api/v1/bookings/{id}` | One booking |
| GET | `/health` | Checks that Redis and Qdrant are reachable |

Errors all look like this: `{"error": {"code": "unsupported_file_type", "message": "…"}}`.

## Configuration

Everything is set through environment variables; [.env.example](.env.example) lists them all. The ones you're most likely to change:

- `GEMINI_API_KEY`: required for chat.
- `LLM_MODEL`: defaults to `gemini-3.6-flash`. Any Gemini model with structured output support works.
- `CHUNK_SIZE` / `CHUNK_OVERLAP`: 800 / 120 characters.
- `RETRIEVAL_TOP_K` / `RETRIEVAL_SCORE_THRESHOLD`: 5 / 0.3.
- `CHAT_HISTORY_MAX_TURNS` / `CHAT_TTL_SECONDS`: how much history to keep, and for how long.

## Limitations

- Scanned (image-only) PDFs aren't supported, because there's no OCR.
- Tables are created at startup. A real deployment would use Alembic migrations.
- Bookings use the server's local time and don't send confirmation emails.
- Large files are processed inside the request. A task queue would be the next step if that became a problem.
