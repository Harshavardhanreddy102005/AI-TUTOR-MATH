# AI Tutor — AP Board Class X Mathematics

This is the evolving FastAPI project for the textbook tutor. It reads the supplied PDF, discovers chapters/lessons/exercises/questions, builds metadata-rich question-aware chunks, persists them in SQLite, provides page-aware local retrieval, and can use verified OpenRouter/Qdrant integrations when configured.

The student interface is a responsive textbook-first workspace: select Class X chapters, expand lessons and exercises, open extracted questions in a dedicated solution view, search the real textbook catalog, ask the tutor with the current chapter as a retrieval filter, and open page-level PDF citations.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.app:app --reload
```

Open http://localhost:8000.

## OpenRouter configuration

Copy `.env.example` to `.env` and set `OPENROUTER_API_KEY` in the backend only. `python-dotenv` loads that file; `.gitignore` excludes it. Never put the key in frontend code. The app defaults to `google/gemma-4-26b-a4b-it:free` and `baai/bge-m3`, but `/api/provider/status` must verify both model IDs before they are used. Image questions require a separate `OPENROUTER_VISION_MODEL`.

Without a working provider, textbook browsing, citations, local retrieval, OCR fallback, and simple arithmetic verification still work. Non-trivial generated explanations clearly report that the provider is unavailable.

## Z.AI answer generation

Z.AI is the primary optional chat provider when `CHAT_PROVIDER=zai`. Configure it in the backend `.env`:

```dotenv
CHAT_PROVIDER=zai
ZAI_API_KEY=
ZAI_BASE_URL=https://api.z.ai/api/paas/v4
ZAI_CHAT_MODEL=glm-4.7-flash
```

The application validates the exact configured model against Z.AI `/models` and never silently substitutes another model. Z.AI is used only for answer generation; BGE-M3 embeddings and Qdrant retrieval remain on the existing OpenRouter path. The published Z.AI pricing table lists GLM-4.7-Flash as free, but account-level quota is not inferred from that table and is reported as unavailable unless the provider exposes it.

## Chat fallback order

With `CHAT_PROVIDER=auto`, answer generation tries configured providers in this order:

1. NVIDIA NIM — `nvidia/nemotron-3-ultra-550b-a55b`
2. Gemini — `gemini-3-flash-preview`
3. Groq — `openai/gpt-oss-20b`
4. Z.AI — `glm-4.7-flash`
5. Local retrieval/math fallback

Each model is independently configurable through provider-specific environment variables. A provider failure is recorded safely and the next configured provider receives the same retrieved textbook context. No API key is returned in provider status or frontend responses.

## Optional DeepSeek answer generation

DeepSeek is an optional chat-only provider. Set these values in the backend `.env` (never in frontend code):

```dotenv
CHAT_PROVIDER=auto
DEEPSEEK_API_KEY=
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_CHAT_MODEL=deepseek-flash
```

`auto` uses the NVIDIA/Gemini/Groq/Z.AI order above. Set `CHAT_PROVIDER=deepseek` or `CHAT_PROVIDER=openrouter` to select those optional legacy providers explicitly. DeepSeek is used only for answer generation when explicitly selected.

The provider status endpoint reports the active provider, model availability, authentication state, and balance availability without returning secrets. Authentication failures, insufficient balance, rate limits, and network failures are bounded and fall back to local retrieval and transparent messaging.

## Useful API checks

```bash
curl http://localhost:8000/api/health
curl http://localhost:8000/api/chapters/class-x
curl http://localhost:8000/api/provider/status
curl http://localhost:8000/api/vector/status
curl http://localhost:8000/api/chunks/status
curl 'http://localhost:8000/api/chunks/samples?limit=5'
curl 'http://localhost:8000/api/search?q=quadratic&limit=10'
curl -X POST http://localhost:8000/api/ask \
  -H 'content-type: application/json' \
  -d '{"question":"What is the HCF of 12 and 18?"}'
```

The PDF is served at `/api/textbooks/ap-class-x-maths/file`. Citation buttons use the actual PDF page number returned by the local index; the response also includes the printed textbook page.

## Current boundary

The extracted chunk metadata is persisted at `data/ai_tutor_chunks.sqlite3` by default and is idempotent across restarts. To create a local Qdrant collection, keep `QDRANT_PATH=./qdrant_data`, configure a verified embedding model, then call `POST /api/vector/reindex`. For a hosted Qdrant instance, use `QDRANT_URL`, `QDRANT_API_KEY`, and the same reindex route. Reindexing is explicit so starting the app does not silently spend embedding credits.

The approved pilot can be reproduced with `python3 scripts/embedding_pilot.py`. It is guarded to select only 10 chunks and refuses to mix with a larger existing collection. The full `/api/vector/reindex` route remains a separate, unapproved action.

Full indexing is now resume-safe through `python3 scripts/full_index.py`. It reads SQLite progress, preserves existing Qdrant points, validates 1,024-dimensional vectors, and stops safely on a failed batch. End-to-end retrieval and answer-generation checks can be run with `python3 scripts/validate_rag.py`.

The original Antigravity source tree, database, and Qdrant collection were not present in the workspace. This implementation extends the restored baseline and keeps local retrieval as a safe fallback when external services are unavailable.
