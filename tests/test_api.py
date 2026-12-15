from fastapi.testclient import TestClient
import asyncio
import os

from backend.app import AskRequest, DeepSeekClient, ProviderClient, ZAIClient, active_chat_client, app, chat_answer, chat_client_candidates, deepseek, provider, zai


client = TestClient(app)


def test_health_and_textbook_are_loaded():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["pages_indexed"] == 400

    textbooks = client.get("/api/textbooks").json()
    assert textbooks[0]["id"] == "ap-class-x-maths"


def test_real_textbook_structure_is_available():
    chapters = client.get("/api/chapters/class-x").json()
    assert len(chapters) == 14
    assert chapters[0]["title"] == "Real Numbers"

    lessons = client.get("/api/lessons/chapter-01").json()
    assert lessons
    exercises = client.get("/api/exercises/lesson-01-2").json()
    assert exercises
    questions = client.get(f"/api/questions/{exercises[0]['id']}").json()
    assert questions


def test_textbook_search_returns_catalog_and_source_results():
    chapter_search = client.get("/api/search", params={"q": "Real Numbers", "limit": 5})
    assert chapter_search.status_code == 200
    assert chapter_search.json()[0]["kind"] == "chapter"
    assert chapter_search.json()[0]["id"] == "chapter-01"

    exercise_search = client.get("/api/search", params={"q": "exercise 1.1", "limit": 5})
    assert exercise_search.status_code == 200
    assert any(item["kind"] == "exercise" and item["number"] == "1.1" for item in exercise_search.json())


def test_persistent_chunk_status_and_samples_are_available():
    status = client.get("/api/chunks/status")
    assert status.status_code == 200
    assert status.json()["chunks"] == 756
    assert status.json()["questions"] == 404

    samples = client.get("/api/chunks/samples?limit=3")
    assert samples.status_code == 200
    assert len(samples.json()) == 3
    assert samples.json()[0]["content_hash"]
    assert samples.json()[0]["pdf_page_number"]


def test_local_calculation_is_transparent_and_verified():
    original_key = provider.api_key
    try:
        provider.api_key = ""
        provider._status_cache = None
        response = client.post("/api/ask", json={"question": "2 + 3 * 4"})
        assert response.status_code == 200
        data = response.json()
        assert data["verified"] is True
        assert "14" in data["answer"]
        assert data["model"] == "local-fallback"
    finally:
        provider.api_key = original_key
        provider._status_cache = None


def test_image_route_explains_missing_configuration():
    response = client.post("/api/ask-image", files={"file": ("question.png", b"not-an-image", "image/png")})
    assert response.status_code == 501


def test_missing_provider_key_is_reported_without_network_access():
    missing = ProviderClient()
    missing.api_key = ""
    status = __import__("asyncio").run(missing.status())
    assert status["configured"] is False
    assert "OPENROUTER_API_KEY" in status["error"]


def test_missing_deepseek_key_is_reported_without_network_access():
    missing = DeepSeekClient()
    missing.api_key = ""
    status = asyncio.run(missing.status())
    assert status["configured"] is False
    assert status["chat_available"] is False
    assert "DEEPSEEK_API_KEY" in status["error"]
    assert "sk-" not in str(status)


def test_missing_zai_key_is_reported_without_network_access():
    missing = ZAIClient()
    missing.api_key = ""
    status = asyncio.run(missing.status())
    assert status["configured"] is False
    assert status["chat_available"] is False
    assert "ZAI_API_KEY" in status["error"]
    assert "test-only-key" not in str(status)


def test_auto_fallback_order_is_stable_and_secret_safe(monkeypatch):
    monkeypatch.setenv("CHAT_PROVIDER", "auto")
    assert [client.provider_name for client in chat_client_candidates()] == ["nvidia", "gemini", "groq", "zai"]
    assert all("api_key" not in str(client.status).lower() for client in chat_client_candidates())


def test_chat_provider_selection_is_explicit_and_secret_safe(monkeypatch):
    original_zai_key = zai.api_key
    original_key = deepseek.api_key
    try:
        zai.api_key = "zai-test-only-key"
        monkeypatch.setenv("CHAT_PROVIDER", "zai")
        assert active_chat_client() is zai
        deepseek.api_key = "test-only-key"
        monkeypatch.setenv("CHAT_PROVIDER", "deepseek")
        assert active_chat_client() is deepseek
        monkeypatch.setenv("CHAT_PROVIDER", "openrouter")
        assert active_chat_client() is provider
        monkeypatch.setenv("CHAT_PROVIDER", "auto")
        assert active_chat_client() is zai
        assert "test-only-key" not in str(active_chat_client().status)
    finally:
        zai.api_key = original_zai_key
        zai._openai_client = None
        deepseek.api_key = original_key
        deepseek._openai_client = None


def test_provider_status_exposes_active_provider_without_secrets(monkeypatch):
    original_zai_key = zai.api_key
    original_key = deepseek.api_key
    try:
        monkeypatch.setenv("CHAT_PROVIDER", "zai")
        zai.api_key = ""
        deepseek.api_key = ""
        response = client.get("/api/provider/status")
        assert response.status_code == 200
        data = response.json()
        assert data["active_chat_provider"] == "zai"
        assert data["chat_provider"]["configured"] is False
        assert "ZAI_API_KEY" in data["chat_provider"]["error"]
        assert "test-only-key" not in str(data)
    finally:
        zai.api_key = original_zai_key
        deepseek.api_key = original_key


def test_retrieved_textbook_context_is_included_in_chat_request():
    captured = {}

    class FakeChatClient:
        provider_name = "deepseek"
        chat_model = "deepseek-flash"
        last_request_error = None

        async def chat(self, messages):
            captured["messages"] = messages
            return "Answer [Source abc123]."

    sources = [{
        "source_id": "abc123",
        "pdf_page_number": 42,
        "printed_page_number": 34,
        "excerpt": "A textbook-derived equation context.",
    }]
    answer = asyncio.run(chat_answer(
        AskRequest(question="Solve the equation."),
        sources,
        {"chat_available": True},
        FakeChatClient(),
    ))
    assert answer
    user_message = captured["messages"][-1]["content"]
    assert "A textbook-derived equation context." in user_message
    assert "PDF page 42" in user_message
    assert "printed page 34" in user_message
    assert "abc123" in user_message


def test_missing_pdf_and_vercel_chunk_store_do_not_crash(tmp_path, monkeypatch):
    from backend.app import TextbookIndex
    from backend.chunk_store import ChunkStore

    missing_index = TextbookIndex(tmp_path / "missing.pdf")
    assert missing_index.loaded is False
    assert missing_index.error
    assert len(missing_index.chapter_rows()) == 14
    assert missing_index.search("quadratic") == []

    monkeypatch.delenv("CHUNK_DB_PATH", raising=False)
    monkeypatch.setenv("VERCEL", "1")
    store = ChunkStore(tmp_path)
    assert store.stats()["chunks"] == 0
