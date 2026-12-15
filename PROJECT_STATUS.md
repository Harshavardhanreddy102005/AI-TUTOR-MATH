# AI Tutor Project Status

Audit date: 2026-12-14

## Existing implementation

| Area | Status | Evidence |
|---|---|---|
| FastAPI backend | Implemented and runnable | `backend/app.py` starts with Uvicorn |
| Static student interface | Implemented and upgraded | `frontend/index.html`; premium textbook-first navigation, search, solution workspace, responsive layout, accessible controls, loading/error states |
| Supplied AP Board textbook loading | Implemented | 400 PDF pages indexed at startup |
| Chapter discovery | Implemented | 14 textbook chapters returned by `/api/chapters/class-x` |
| Lesson and exercise discovery | Partially implemented | Extracted from the PDF's text layer; legacy font spacing can affect headings |
| Question browsing | Partially implemented | 404 detected question entries; extraction still needs validation against every exercise |
| PDF citations | Partially implemented | Local page metadata and PDF hash links exist; no coordinate highlights |
| Local retrieval | Implemented fallback | Token-overlap retrieval remains available and is combined with Qdrant semantic results when vectors are available |
| OpenRouter chat | Implemented with verified model gate | `.env` loading, bounded exponential retry handling, `Retry-After` parsing, and safe 429 fallback remain available as an optional chat provider |
| NVIDIA NIM chat | Implemented and live verified | OpenAI-compatible provider with catalog validation, safe fallback, and successful live completion using `nvidia/nemotron-3-ultra-550b-a55b` |
| Gemini chat | Implemented and live verified | OpenAI-compatible provider with catalog validation, safe fallback, and successful live completion using `gemini-3-flash-preview` |
| Groq chat | Implemented and live verified | OpenAI-compatible provider with catalog validation, safe fallback, and successful live completion using `openai/gpt-oss-20b` |
| Z.AI chat | Implemented, live API partially verified | OpenAI-compatible `AsyncOpenAI` client, exact `glm-4.7-flash` configuration, `/models` validation, safe quota/model/auth/rate-limit/network handling, and local fallback are implemented; the model accepted a real completion but four of five RAG calls were rate-limited |
| DeepSeek chat | Implemented optional provider | OpenAI-compatible `AsyncOpenAI` client remains available with explicit selection, model validation, balance/auth/rate-limit/network handling, and local fallback |
| OpenRouter embeddings | Implemented and verified | BGE-M3 `/embeddings` probe passed with dimension 1024; indexing is explicit |
| Qdrant | Fully indexed | Qdrant collection `ap_class_x_maths` contains exactly 756 vectors at dimension 1024, matching SQLite |
| OCR for scanned pages | Implemented as fallback | OCR runs only when a page has no usable text layer; current supplied PDF needed 0 OCR pages |
| Mathematical verification | Partially implemented | SymPy verifies safe simple expressions and generated simple answers; broad proof verification is not claimed |
| Image questions | Partially implemented | Backend route and frontend upload control exist; it correctly returns configuration status when no vision model is set |
| Persistent metadata/database | Implemented | SQLite stores 756 metadata-rich chunks with content hashes; restart indexing is idempotent |
| Resumable embedding progress | Implemented | Per-chunk progress, attempts, failures and point IDs are stored in SQLite; rerun found 0 pending chunks |
| Ingestion/re-ingestion jobs | Missing | No upload, status, duplicate detection, or delete workflow |
| Secure environment loading | Implemented | `python-dotenv`, complete `.env.example`, secret-safe `.gitignore`, and local `.env` permissions are configured |
| Textbook-first navigation UI | Implemented | Real Class X → chapter → lesson → exercise → question flow backed by the existing textbook APIs; no chapter or question lists are hardcoded |
| Global textbook search | Implemented | New `GET /api/search` searches real chapter, lesson, exercise and indexed source/question metadata without creating a second vector index |
| Dedicated solution workspace | Implemented | Selecting an extracted question shows its original text, metadata, generated/local answer, verification label and clickable PDF source cards |
| Reference-inspired visual system | Implemented | Dark cinematic navy surface, warm gold/cyan accents, editorial heading scale, glass panels, subtle grid lighting, restrained transitions and responsive breakpoints inspired by the inspected reference |

## Current API smoke test results

- `GET /api/health`: passed; 400 pages loaded.
- `GET /api/chapters/class-x`: passed; 14 chapters returned.
- `GET /api/lessons/chapter-01`: passed.
- `GET /api/exercises/lesson-01-2`: passed.
- `GET /api/questions/{exercise_id}`: passed for the detected exercise.
- `GET /api/search?q=Real%20Numbers`: passed; returned the real Chapter 01 catalog record.
- `GET /api/search?q=exercise%201.1`: passed; returned the real Exercise 1.1 record and source results.
- `POST /api/ask`: passed with local fallback and source results.
- `GET /api/textbooks/ap-class-x-maths/file`: works for normal PDF GET requests.
- `GET /api/provider/status`: passed; active provider and model are reported without secrets. In this environment DeepSeek is unconfigured, so auto mode preserves OpenRouter.
- Real OpenRouter chat request: tested after the earlier HTTP 429; a later request succeeded. The bounded retry path is covered by unit tests and keeps local fallback available.
- Missing-key and invalid-key checks: passed; credentials are rejected without exposing the key.
- `Retry-After` and exponential backoff tests: passed; retry count is bounded by `OPENROUTER_MAX_RETRIES`.
- `GET /api/vector/status`: passed; local Qdrant collection is configured with dimension 1024 and 756 points.
- Embedding endpoint: passed with real BGE-M3 probe and full approved indexing; no reindex was triggered during DeepSeek integration.
- `GET /api/chunks/status`: passed; persistent SQLite index contains 756 chunks and 404 question chunks.
- `GET /api/chunks/samples`: passed; samples preserve metadata, content hashes, extracted text, supporting context, and PDF page references.
- SQLite restart/idempotency test: passed; a second persistence pass inserts 0 duplicate rows.
- Approved embedding pilot: passed; 10 representative SQLite chunks were embedded, all vectors had exactly 1024 dimensions, and exactly 10 Qdrant points were stored.
- Pilot semantic retrieval: passed; returned chunks retained chapter, lesson, exercise, question, PDF page, and printed page metadata.
- Pilot metadata filter: passed for chapter `chapter-01` and exercise `1.1`; all filtered results matched both fields.
- Pilot citation validation: passed; returned Qdrant metadata matched the SQLite source rows for all five semantic results.
- Pilot mathematics answer attempt: retrieved the Polynomials Exercise 3.1 Question 1 context, but OpenRouter returned HTTP 429 after 3 bounded attempts; no generated answer was claimed.
- Provider credits check: aggregate `/credits` reported `total_credits=0` and `total_usage=0.030894407` before and after the recovery check. The pilot-specific cost delta could not be isolated because the first embedding call completed before the initial usage snapshot; the provider did not expose a per-request cost in this response.
- `pytest -q`: 13 tests passed, including DeepSeek missing-key, provider-selection, secret-safety, active-provider status, and retrieved-context inclusion checks.
- DeepSeek integration tests: local missing-key, provider-selection, secret-safety, and active-provider status checks were added; real DeepSeek API tests are pending backend `.env` configuration because no `DEEPSEEK_API_KEY` is present.
- Full indexing: passed; 746 remaining chunks processed in 24 batches of 32, with 0 embedding failures.
- Full indexing resume check: passed; 0 pending chunks, 0 new embedding requests, and 756 Qdrant points preserved.
- Five-question end-to-end RAG run: query embedding, Qdrant retrieval, keyword retrieval, combined context and metadata filters executed for all five questions.
- End-to-end semantic top results matched the target textbook question for all five tests: PDF pages 10, 37, 58, 94 and 114.
- End-to-end chapter/lesson/exercise filters passed for all five tests.
- Citation validation passed after result metadata correction for all five tests; every checked chunk matched SQLite page, printed page, exercise and question metadata.
- OpenRouter answer generation succeeded for 1 of 5 tests; 4 returned HTTP 429 after 3 bounded attempts. Local retrieval and citations remained available in all cases.
- OCR fallback: code path compiled; supplied PDF had 0 pages requiring OCR.
- Image-question route: passed configuration guard; no vision model is configured.
- `pytest -q`: 17 tests passed, including search route coverage, fallback-order, provider-selection, missing-key behavior, retrieved-context handling, and bounded 429 handling.

## Immediate implementation stages

1. Add provider-aware rate-limit smoothing or a user-visible retry state for Z.AI’s 429 responses.
2. Continue broader RAG evaluation with ambiguous and out-of-textbook questions using the selected chat provider.
3. Add production Qdrant deployment configuration and monitoring if needed.

## Full indexing and RAG results

- SQLite chunks: 756
- Qdrant points: 756
- Missing point IDs: none
- Extra point IDs: none
- Duplicate point IDs: none
- Embedding dimension: 1,024 for every indexed vector
- Remaining chunks after indexing: 0
- Embedding failures: 0
- Indexing batches: 24
- Embedding requests for remaining chunks: 24
- Provider aggregate usage before indexing: `total_usage=0.030894407`
- Provider aggregate usage after indexing: `total_usage=0.034290987`
- Provider-reported usage delta during indexing: `0.003396580000000003`
- The provider returned aggregate usage only; no per-request price was exposed, so no per-request cost is claimed
- Five-question validation query embeddings: 5
- Validation answer generations: 1 succeeded, 4 rate-limited with HTTP 429
- Post-integration point integrity check: 756 SQLite chunk IDs vs 756 Qdrant payload chunk IDs; missing 0, extra 0, duplicates 0

## Persistent chunk and embedding estimate

- PDF pages processed: 400
- Chapters detected: 14
- Lessons detected: 78
- Exercises detected: 45
- Questions extracted: 404
- Persistent chunks created: 756 (352 page chunks + 404 question-aware chunks)
- Average extracted chunk text: 1,609 characters / approximately 349 whitespace-delimited words
- Approximate token range: 304,103 tokens using characters ÷ 4, or 342,674 using words × 1.3; exact tokenizer counts were unavailable because `tiktoken` is not installed
- Planned BGE-M3 batch size: 32 chunks
- Estimated embedding requests: 24
- Expected embedding dimension: 1,024
- Embeddings generated during full indexing: 756 total, including the approved 10-vector pilot and 746 remaining chunks
- Qdrant vectors written during full indexing: 756 total; no vectors were rewritten during this provider integration stage
- Current OpenRouter catalog pricing for `google/gemma-4-26b-a4b-it:free`: prompt and completion prices returned as 0
- `baai/bge-m3` worked through `/embeddings` at dimension 1,024 but was not listed in the model catalog response with pricing, so no embedding cost is claimed or invented

## Known limitation

The original Antigravity source tree, database, and Qdrant collection were not present in the workspace. The work therefore extends the restored FastAPI baseline rather than modifying an unavailable upstream implementation.

## DeepSeek integration status

- Official API shape checked: OpenAI-compatible chat completions at DeepSeek’s `/chat/completions` endpoint, accessed by the SDK with the configured `https://api.deepseek.com` base URL.
- Model policy: the configured model is validated against DeepSeek `/models`; the example default is `deepseek-flash`, which is the currently documented model. The legacy `deepseek-chat` value is not silently substituted if explicitly configured and unavailable.
- Active-provider policy: `CHAT_PROVIDER=auto` selects DeepSeek only when `DEEPSEEK_API_KEY` is present; otherwise it preserves OpenRouter. Explicit `deepseek` selection never silently switches to OpenRouter.
- Embeddings: unchanged; BGE-M3 query and indexing embeddings continue through the existing OpenRouter client, with Qdrant’s 756 vectors and SQLite’s 756 chunks untouched.
- Live DeepSeek answer count: 0 successful, 1 direct completion failed, and 5 RAG completions failed because the provider reported insufficient balance. The integration is not marked fully successful because no answer was generated.

## DeepSeek live verification — 2026-12-13

- Secret handling: `DEEPSEEK_API_KEY` was detected through a process environment variable; its value was never printed, persisted, returned by an API, or placed in the frontend.
- Provider selection: with `CHAT_PROVIDER=deepseek`, `active_chat_client()` selected DeepSeek.
- Models check: DeepSeek `/models` request authenticated successfully (`auth_verified=true`, `models_endpoint=true`). The configured model was `deepseek-flash`; the provider status reported `chat_available=false` together with `balance_available=false` and `DeepSeek reports insufficient balance`.
- Direct live completion: 1 request was sent for `2 + 3`; it failed with a sanitized `APIStatusError` and `DeepSeek reports insufficient balance`. No response text was claimed.
- Five-question RAG test: 5 OpenRouter BGE-M3 query embeddings, Qdrant semantic retrieval, keyword retrieval, context assembly, metadata filtering, and citation checks completed without writing vectors or chunks. Target questions were from Real Numbers (PDF 10), Sets (PDF 37), Polynomials (PDF 58), Pair of Linear Equations (PDF 94), and Quadratic Equations (PDF 114).
- Retrieval/citation results: all 5 metadata filters passed and all 5 citation validations passed against SQLite records, including chapter, lesson, exercise, question, PDF page, printed page, and chunk IDs. No generated answer was available to validate for answer-text citations because all 5 chat calls failed before generation.
- RAG answer-generation results: 0/5 succeeded; 5/5 returned the same sanitized insufficient-balance error. The active chat provider was DeepSeek for all five attempts.
- Authentication error handling: a separate invalid-key `/models` check returned `auth_verified=false` and the safe message `DeepSeek credentials were not accepted`; no secret was exposed.
- Rate-limit handling: a deterministic provider-client test raised HTTP 429 three times, respected the bounded retry count of 3, and returned `HTTP 429 from DeepSeek after 3 attempt(s)`. No live 429 occurred because the account failed with insufficient balance first.
- Provider usage/cost: DeepSeek returned no successful usage or cost information because all chat requests failed before completion. OpenRouter reported a query-embedding usage delta of `0.00000328` during the five-question run; this is not attributed to DeepSeek.
- Data preservation after testing: SQLite remained at 756 chunks and Qdrant remained at 756 points with vector dimension 1024; no re-indexing or deletion occurred.

## Z.AI integration status — 2026-12-13

- Active provider configuration: `CHAT_PROVIDER=zai`; the runtime selected Z.AI without exposing credentials.
- Configured model: `glm-4.7-flash`; base URL: `https://api.z.ai/api/paas/v4`.
- Official API verification: Z.AI documents OpenAI-compatible SDK usage and the `/paas/v4/chat/completions` endpoint. The authenticated `/models` request returned 13 models, but its catalog did not include `glm-4.7-flash`; it did include `glm-4.7` and other GLM models. The application does not silently substitute any of them.
- Live model behavior: one real completion using the exact configured `glm-4.7-flash` model succeeded, demonstrating that the chat endpoint accepted it despite the catalog omission. The status endpoint reports `model_catalog_match=false` and `chat_request_allowed=true` so the application can attempt the exact configured model and handle the provider’s actual response.
- Published pricing/quota: Z.AI’s official pricing page lists GLM-4.7-Flash as Free for input, cached input, cached storage, and output. The authenticated account did not expose an account-level quota field through `/models`; therefore account-specific free quota is not claimed as confirmed.
- Five-question RAG test: 5 query embeddings through unchanged OpenRouter BGE-M3, Qdrant semantic retrieval, keyword retrieval, context assembly, filters, and citations completed. The questions covered Real Numbers (PDF 10), Sets (PDF 37), Polynomials (PDF 58), Pair of Linear Equations (PDF 94), and Quadratic Equations (PDF 114).
- Retrieval/citations: 5/5 metadata filters passed and 5/5 citation validations matched SQLite chunk IDs, chapter, lesson, exercise, question, PDF page, and printed page. The Qdrant and SQLite data remained read-only.
- Z.AI answer generation: 1/5 textbook answers succeeded; 4/5 returned HTTP 429 after 3 bounded attempts. The successful answer was for the Sets question and received the retrieved context. The four failed requests used the safe local fallback; no answer was invented.
- Additional endpoint tests: simple arithmetic, ambiguous wording, and out-of-textbook questions all attempted Z.AI through `/api/ask`; each encountered the bounded HTTP 429 path and returned a transparent local-fallback response with retrieved source metadata.
- Error handling: local tests covered missing Z.AI key, provider selection, secret-safe status, and bounded 429 handling. No invalid-key live request was made with the supplied key; malformed/invalid credential handling remains covered by the provider’s sanitized 401 path and tests.
- Provider status: `/api/provider/status` returned active provider `zai`, model `glm-4.7-flash`, authentication state, catalog mismatch, and no credential value.
- Final preservation check: SQLite 756 chunks; Qdrant 756 points; dimension 1024; missing IDs 0; extra IDs 0; duplicate IDs 0; no re-index, deletion, collection recreation, or embedding-model change.
- Integration conclusion: Z.AI connectivity and one real exact-model completion passed, but full end-to-end answer generation is not yet fully successful because 4/5 textbook requests were rate-limited.

## Multi-provider fallback verification — 2026-12-13

- Configured fallback order: NVIDIA NIM → Gemini → Groq → Z.AI → local retrieval fallback.
- NVIDIA account: authenticated `/v1/models` returned 33 models. `nvidia/nemotron-3-ultra-550b-a55b` returned a successful real arithmetic completion.
- Gemini account: authenticated OpenAI-compatible model catalog returned 70 models. `gemini-3-flash-preview` returned a successful real arithmetic completion. An older tested `gemini-2.5-flash` request returned HTTP 404 and was not selected.
- Groq account: authenticated `/openai/v1/models` returned 11 models. `openai/gpt-oss-20b` returned a successful real arithmetic completion.
- Auto-provider RAG/API test: with all four keys supplied only through the process environment, the candidate order was exactly NVIDIA, Gemini, Groq, Z.AI. A textbook HCF question succeeded through NVIDIA and returned five retrieved source records, including PDF citations.
- Fallback test: an intentionally invalid NVIDIA model produced a sanitized HTTP 404, then the same retrieved-context request succeeded through Gemini. No key or raw provider response was exposed.
- Local fallback: remains the final path when all configured providers fail; provider attempts and safe error categories are returned without credentials.
- Data preservation: SQLite remains at 756 chunks and Qdrant remains at 756 points with dimension 1024; no indexing, deletion, collection recreation, or embedding changes were performed.

## Interface upgrade — 2026-12-14

### Reference inspection

- The live Maanu AI Tab landing page was inspected in a browser.
- The implementation uses its broad visual language only: dark/navy cinematic surfaces, warm gold and cool blue accents, large editorial headings, compact utility navigation, rounded glass-like panels, soft glow, and restrained motion.
- Maanu branding, logo, copy, student imagery, and proprietary assets were not copied.
- The exact reference font was not exposed in the inspection surface, so the UI uses the existing system/Inter-style sans-serif stack for reliable local rendering.

### Existing features preserved

- FastAPI backend and all existing textbook, retrieval, provider, embedding, Qdrant, SQLite, citation, SymPy and `/api/ask` behavior remain in place.
- All 756 SQLite chunks and all 756 Qdrant vectors were left unchanged; no indexing or collection operation was run for this interface work.

### Newly implemented

- Responsive textbook-first dashboard for AP Board Class X Mathematics.
- Real chapter rail using all 14 chapter records from `/api/chapters/class-x`.
- Expandable lesson rows using `/api/lessons/{chapter_id}`.
- Exercise selection using `/api/exercises/{lesson_id}`.
- Question browsing using `/api/questions/{exercise_id}`.
- Dedicated question solution view with chapter, lesson, exercise, question text, provider/local-fallback label, SymPy verification label, retrieved source cards, PDF page links, and printed-page metadata.
- Global search across real chapter, lesson, exercise and local indexed source/question metadata using `/api/search`.
- Accessible focus states, button labels, keyboard-friendly controls, loading states, empty states, error states and responsive layouts for narrower screens.
- No fake progress, statistics, textbook content, answers, or citations were added.

### Interface validation

- Backend route and data tests passed for all 14 chapters, lessons, exercises, questions and the new search endpoint.
- `python3 -m py_compile backend/app.py`: passed.
- `pytest -q`: 17 passed, 2 dependency deprecation warnings.
- Browser inspection of the external reference: completed.
- Local browser preview attempt: the browser surface returned its environment's `Missing or invalid bearer token` page for `127.0.0.1`; therefore interactive browser click-through screenshots could not be completed from that surface. The frontend was still syntax-checked and its data routes were exercised through FastAPI `TestClient`.

### Files modified in this stage

- `frontend/index.html` — replaced the compact prototype with the responsive textbook-first learning workspace.
- `backend/app.py` — added the read-only `/api/search` route and safe catalog/source matching.
- `tests/test_api.py` — added chapter and exercise search coverage.
- `PROJECT_STATUS.md` — recorded the interface audit and validation results.
