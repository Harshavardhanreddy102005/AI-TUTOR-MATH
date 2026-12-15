"""AI Tutor API for the AP Board Class X Mathematics textbook.

The app is deliberately file-backed so it can run immediately after the textbook
is placed beside this project. OpenRouter and Qdrant are optional integrations:
the local index remains useful for browsing, citations, and simple verification
when credentials are not configured.
"""

from __future__ import annotations

import base64
import asyncio
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import fitz
import httpx
import sympy as sp
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from backend.chunk_store import ChunkStore
from backend.rag_store import QdrantStore


ROOT = Path(__file__).resolve().parents[1]
# Accept the backend-local `.env` used by local development and the project-root
# `.env` used by the restored baseline. Process-manager environment variables
# take precedence, and the first file wins when both define the same variable.
for env_path in (Path(__file__).resolve().parent / ".env", ROOT / ".env"):
    load_dotenv(env_path, override=False)
PDF_PATH = Path(os.getenv("TEXTBOOK_PDF_PATH", ROOT / "AP-board-Maths-Class-10-Textbook.pdf"))
if not PDF_PATH.is_absolute():
    PDF_PATH = (ROOT / PDF_PATH).resolve()
FRONTEND_PATH = ROOT / "frontend"

CHAPTERS = [
    ("01", "Real Numbers", 1, 24),
    ("02", "Sets", 25, 46),
    ("03", "Polynomials", 47, 72),
    ("04", "Pair of Linear Equations in Two Variables", 73, 100),
    ("05", "Quadratic Equations", 101, 124),
    ("06", "Progressions", 125, 158),
    ("07", "Coordinate Geometry", 159, 190),
    ("08", "Similar Triangles", 191, 224),
    ("09", "Tangents and Secants to a Circle", 225, 244),
    ("10", "Mensuration", 245, 268),
    ("11", "Trigonometry", 269, 293),
    ("12", "Applications of Trigonometry", 294, 304),
    ("13", "Probability", 305, 322),
    ("14", "Statistics", 323, 352),
]
PDF_OFFSET = 8  # printed page 1 starts at PDF page 9 in this edition


def clean(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def source_id_for_page(pdf_page_number: int) -> str:
    return hashlib.sha1(f"{PDF_PATH.name}:{pdf_page_number}".encode()).hexdigest()[:12]


class ProviderClient:
    """Small OpenRouter client with safe status reporting and no secret logging."""

    def __init__(self) -> None:
        self.provider_name = "openrouter"
        self.base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
        self.api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        self.chat_model = os.getenv("OPENROUTER_CHAT_MODEL", "google/gemma-4-26b-a4b-it:free")
        self.embedding_model = os.getenv("OPENROUTER_EMBEDDING_MODEL", "baai/bge-m3")
        self.max_retries = self._bounded_int("OPENROUTER_MAX_RETRIES", 2, 0, 5)
        self.retry_base_seconds = self._bounded_float("OPENROUTER_RETRY_BASE_SECONDS", 1.0, 0.1, 10.0)
        self.retry_max_seconds = self._bounded_float("OPENROUTER_RETRY_MAX_SECONDS", 20.0, 1.0, 60.0)
        self.chat_timeout_seconds = self._bounded_float("OPENROUTER_CHAT_TIMEOUT_SECONDS", 45.0, 5.0, 180.0)
        self.embedding_timeout_seconds = self._bounded_float("OPENROUTER_EMBEDDING_TIMEOUT_SECONDS", 90.0, 5.0, 300.0)
        self._status_cache: tuple[float, dict[str, Any]] | None = None
        self.last_request_error: str | None = None

    @staticmethod
    def _bounded_int(name: str, default: int, minimum: int, maximum: int) -> int:
        try:
            return max(minimum, min(maximum, int(os.getenv(name, str(default)))))
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _bounded_float(name: str, default: float, minimum: float, maximum: float) -> float:
        try:
            return max(minimum, min(maximum, float(os.getenv(name, str(default)))))
        except (TypeError, ValueError):
            return default

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": os.getenv("APP_URL", "http://localhost:8000"),
            "X-Title": "AI Tutor Mathematics",
        }

    def _retry_delay(self, response: httpx.Response, attempt: int) -> float:
        """Use Retry-After when valid, otherwise bounded exponential backoff."""
        retry_after = response.headers.get("retry-after", "").strip()
        if retry_after:
            try:
                return min(self.retry_max_seconds, max(0.0, float(retry_after)))
            except ValueError:
                try:
                    retry_at = parsedate_to_datetime(retry_after)
                    if retry_at.tzinfo is None:
                        retry_at = retry_at.replace(tzinfo=timezone.utc)
                    seconds = (retry_at - datetime.now(timezone.utc)).total_seconds()
                    return min(self.retry_max_seconds, max(0.0, seconds))
                except (TypeError, ValueError, OverflowError):
                    pass
        return min(self.retry_max_seconds, self.retry_base_seconds * (2 ** attempt))

    async def _post_json(self, path: str, payload: dict[str, Any], timeout: float) -> httpx.Response:
        retryable = {408, 429, 500, 502, 503, 504}
        attempts = self.max_retries + 1
        async with httpx.AsyncClient(timeout=timeout) as client:
            for attempt in range(attempts):
                response = await client.post(f"{self.base_url}{path}", headers=self._headers(), json=payload)
                if response.status_code not in retryable or attempt == attempts - 1:
                    self._last_attempt_count = attempt + 1
                    return response
                await asyncio.sleep(self._retry_delay(response, attempt))
        raise RuntimeError("Provider request loop ended unexpectedly")

    async def status(self, force: bool = False) -> dict[str, Any]:
        if not self.configured:
            return {"configured": False, "chat_model": self.chat_model, "embedding_model": self.embedding_model, "error": "OPENROUTER_API_KEY is not configured"}
        now = time.monotonic()
        if not force and self._status_cache and now - self._status_cache[0] < 300:
            return self._status_cache[1]
        result: dict[str, Any] = {"configured": True, "auth_verified": False, "chat_model": self.chat_model, "embedding_model": self.embedding_model, "chat_available": False, "embedding_available": False}
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                credits_response = await client.get(f"{self.base_url}/credits", headers=self._headers())
                credits_response.raise_for_status()
                result["auth_verified"] = True
                response = await client.get(f"{self.base_url}/models", headers=self._headers())
            response.raise_for_status()
            model_ids = {str(model.get("id")) for model in response.json().get("data", [])}
            result["chat_available"] = self.chat_model in model_ids
            result["embedding_available"] = self.embedding_model in model_ids
            result["models_endpoint"] = True
            if not result["chat_available"]:
                result["chat_error"] = "Configured chat model was not returned by /models"
            if not result["embedding_available"]:
                # Some providers omit embedding-only models from /models. Verify
                # the actual endpoint before rejecting BGE-M3.
                try:
                    probe = await self.embed(["AI Tutor embedding capability probe"])
                    result["embedding_available"] = bool(probe and probe[0])
                    if result["embedding_available"]:
                        result["embedding_dimension"] = len(probe[0])
                    else:
                        result["embedding_error"] = "Embedding endpoint returned no vector"
                except Exception as probe_exc:
                    result["embedding_error"] = f"Embedding endpoint check failed: {type(probe_exc).__name__}"
        except Exception as exc:
            result["models_endpoint"] = False
            result["error"] = f"Provider check failed: {type(exc).__name__}"
            if not result["auth_verified"]:
                result["auth_error"] = "Provider credentials were not accepted"
        self._status_cache = (now, result)
        return result

    async def chat(self, messages: list[dict[str, Any]]) -> str:
        self.last_request_error = None
        try:
            response = await self._post_json("/chat/completions", {"model": self.chat_model, "messages": messages, "temperature": 0.2}, self.chat_timeout_seconds)
            response.raise_for_status()
            data = response.json()
            return str(data["choices"][0]["message"]["content"])
        except httpx.HTTPStatusError as exc:
            self.last_request_error = f"HTTP {exc.response.status_code} from {self.provider_name} after {getattr(self, '_last_attempt_count', self.max_retries + 1)} attempt(s)"
            raise
        except Exception as exc:
            self.last_request_error = type(exc).__name__
            raise

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = await self._post_json("/embeddings", {"model": self.embedding_model, "input": texts}, self.embedding_timeout_seconds)
        response.raise_for_status()
        rows = sorted(response.json().get("data", []), key=lambda row: row.get("index", 0))
        return [list(map(float, row["embedding"])) for row in rows]

    async def credits(self) -> dict[str, Any]:
        """Return only provider-reported aggregate credit fields, never secrets."""
        if not self.configured:
            return {"available": False, "error": "OPENROUTER_API_KEY is not configured"}
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                response = await client.get(f"{self.base_url}/credits", headers=self._headers())
            response.raise_for_status()
            data = response.json().get("data", {})
            return {
                "available": True,
                "total_credits": data.get("total_credits"),
                "total_usage": data.get("total_usage"),
            }
        except Exception as exc:
            return {"available": False, "error_type": type(exc).__name__}


class DeepSeekClient(ProviderClient):
    """OpenAI-compatible DeepSeek chat-completions client.

    Embeddings remain owned by the OpenRouter ProviderClient above. This class
    is chat-only and never changes the BGE-M3/Qdrant path.
    """

    def __init__(self) -> None:
        self.provider_name = "deepseek"
        self.base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
        self.api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        # DeepSeek's current documented model is deepseek-flash. An explicit
        # environment value is always validated against /models before use.
        self.chat_model = os.getenv("DEEPSEEK_CHAT_MODEL", "deepseek-flash")
        self.embedding_model = ""
        self.max_retries = self._bounded_int("DEEPSEEK_MAX_RETRIES", self._bounded_int("OPENROUTER_MAX_RETRIES", 2, 0, 5), 0, 5)
        self.retry_base_seconds = self._bounded_float("DEEPSEEK_RETRY_BASE_SECONDS", self._bounded_float("OPENROUTER_RETRY_BASE_SECONDS", 1.0, 0.1, 10.0), 0.1, 10.0)
        self.retry_max_seconds = self._bounded_float("DEEPSEEK_RETRY_MAX_SECONDS", self._bounded_float("OPENROUTER_RETRY_MAX_SECONDS", 20.0, 1.0, 60.0), 1.0, 60.0)
        self.chat_timeout_seconds = self._bounded_float("DEEPSEEK_CHAT_TIMEOUT_SECONDS", self._bounded_float("OPENROUTER_CHAT_TIMEOUT_SECONDS", 45.0, 5.0, 180.0), 5.0, 180.0)
        self.embedding_timeout_seconds = 90.0
        self._status_cache: tuple[float, dict[str, Any]] | None = None
        self.last_request_error: str | None = None
        self._openai_client: AsyncOpenAI | None = None
        self._live_model_verified = False

    def _client(self) -> AsyncOpenAI:
        if not self.configured:
            raise RuntimeError("DEEPSEEK_API_KEY is not configured")
        if self._openai_client is None:
            self._openai_client = AsyncOpenAI(
                api_key=self.api_key,
                # DeepSeek's documented endpoint is
                # https://api.deepseek.com/chat/completions. The OpenAI SDK
                # appends /chat/completions to the configured base URL.
                base_url=self.base_url,
                timeout=self.chat_timeout_seconds,
                max_retries=0,
            )
        return self._openai_client

    @staticmethod
    def _exception_status(exc: Exception) -> int | None:
        value = getattr(exc, "status_code", None)
        return int(value) if isinstance(value, int) else None

    @staticmethod
    def _exception_retry_after(exc: Exception) -> str:
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None)
        return str(headers.get("retry-after", "")).strip() if headers else ""

    def _safe_error(self, exc: Exception, attempts: int) -> str:
        status = self._exception_status(exc)
        if status == 401:
            return "DeepSeek authentication failed"
        if status == 402:
            return "DeepSeek reports insufficient balance"
        if status in {403}:
            return "DeepSeek request was not authorized"
        if status == 429:
            return f"HTTP 429 from DeepSeek after {attempts} attempt(s)"
        if status in {408, 500, 502, 503, 504}:
            return f"DeepSeek temporarily unavailable after {attempts} attempt(s)"
        if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
            return "DeepSeek request timed out"
        return f"DeepSeek request failed: {type(exc).__name__}"

    async def chat(self, messages: list[dict[str, Any]]) -> str:
        """Use DeepSeek's OpenAI-compatible SDK with bounded application retries."""
        self.last_request_error = None
        attempts = self.max_retries + 1
        client = self._client()
        for attempt in range(attempts):
            try:
                completion = await client.chat.completions.create(
                    model=self.chat_model,
                    messages=messages,
                    temperature=0.2,
                )
                content = completion.choices[0].message.content if completion.choices else None
                if not content:
                    raise RuntimeError("DeepSeek returned no answer content")
                return str(content)
            except Exception as exc:
                status = self._exception_status(exc)
                retryable = status in {408, 429, 500, 502, 503, 504} or status is None
                if retryable and attempt < attempts - 1:
                    # Reuse the same bounded Retry-After/exponential policy as
                    # the existing OpenRouter client without exposing response text.
                    retry_after = self._exception_retry_after(exc)
                    fake_response = httpx.Response(429, headers={"retry-after": retry_after}) if retry_after else httpx.Response(429)
                    await asyncio.sleep(self._retry_delay(fake_response, attempt))
                    continue
                self.last_request_error = self._safe_error(exc, attempt + 1)
                raise

    async def status(self, force: bool = False) -> dict[str, Any]:
        if not self.configured:
            return {
                "provider": self.provider_name,
                "configured": False,
                "auth_verified": False,
                "chat_model": self.chat_model,
                "chat_available": False,
                "error": "DEEPSEEK_API_KEY is not configured",
            }
        now = time.monotonic()
        if not force and self._status_cache and now - self._status_cache[0] < 300:
            return self._status_cache[1]
        result: dict[str, Any] = {
            "provider": self.provider_name,
            "configured": True,
            "auth_verified": False,
            "chat_model": self.chat_model,
            "chat_available": False,
            "balance_available": None,
        }
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                models_response = await client.get(f"{self.base_url}/models", headers=self._headers())
                models_response.raise_for_status()
                result["auth_verified"] = True
                model_ids = {str(model.get("id")) for model in models_response.json().get("data", [])}
                result["models_endpoint"] = True
                result["chat_available"] = self.chat_model in model_ids
                if not result["chat_available"]:
                    result["chat_error"] = "Configured DeepSeek chat model was not returned by /models"
                balance_response = await client.get(f"{self.base_url}/user/balance", headers=self._headers())
                if balance_response.status_code == 200:
                    balance_data = balance_response.json()
                    result["balance_available"] = bool(balance_data.get("is_available"))
                    if not result["balance_available"]:
                        result["balance_error"] = "DeepSeek reports insufficient balance"
                else:
                    result["balance_error"] = "DeepSeek balance status was unavailable"
                if result["balance_available"] is False:
                    result["chat_available"] = False
        except httpx.HTTPStatusError as exc:
            result["models_endpoint"] = False
            if exc.response.status_code in {401, 403}:
                result["auth_error"] = "DeepSeek credentials were not accepted"
            else:
                result["error"] = f"DeepSeek provider check failed: HTTP {exc.response.status_code}"
        except Exception as exc:
            result["models_endpoint"] = False
            result["error"] = f"DeepSeek provider check failed: {type(exc).__name__}"
        self._status_cache = (now, result)
        return result


class ZAIClient(DeepSeekClient):
    """OpenAI-compatible Z.AI chat client; embeddings remain on OpenRouter."""

    def __init__(self) -> None:
        self.provider_name = "zai"
        self.base_url = os.getenv("ZAI_BASE_URL", "https://api.z.ai/api/paas/v4").rstrip("/")
        self.api_key = os.getenv("ZAI_API_KEY", "").strip()
        self.chat_model = os.getenv("ZAI_CHAT_MODEL", "glm-4.7-flash")
        self.embedding_model = ""
        self.max_retries = self._bounded_int("ZAI_MAX_RETRIES", self._bounded_int("OPENROUTER_MAX_RETRIES", 2, 0, 5), 0, 5)
        self.retry_base_seconds = self._bounded_float("ZAI_RETRY_BASE_SECONDS", self._bounded_float("OPENROUTER_RETRY_BASE_SECONDS", 1.0, 0.1, 10.0), 0.1, 10.0)
        self.retry_max_seconds = self._bounded_float("ZAI_RETRY_MAX_SECONDS", self._bounded_float("OPENROUTER_RETRY_MAX_SECONDS", 20.0, 1.0, 60.0), 1.0, 60.0)
        self.chat_timeout_seconds = self._bounded_float("ZAI_CHAT_TIMEOUT_SECONDS", self._bounded_float("OPENROUTER_CHAT_TIMEOUT_SECONDS", 45.0, 5.0, 180.0), 5.0, 180.0)
        self.embedding_timeout_seconds = 90.0
        self._status_cache: tuple[float, dict[str, Any]] | None = None
        self.last_request_error: str | None = None
        self._openai_client: AsyncOpenAI | None = None
        self._live_model_verified = False

    def _safe_error(self, exc: Exception, attempts: int) -> str:
        status = self._exception_status(exc)
        if status == 401:
            return "Z.AI authentication failed"
        if status in {402, 403}:
            return "Z.AI request was not authorized or has insufficient quota"
        if status == 429:
            return f"HTTP 429 from Z.AI after {attempts} attempt(s)"
        if status in {408, 500, 502, 503, 504}:
            return f"Z.AI temporarily unavailable after {attempts} attempt(s)"
        if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
            return "Z.AI request timed out"
        if status is not None:
            return f"Z.AI request rejected (HTTP {status})"
        return f"Z.AI request failed: {type(exc).__name__}"

    async def status(self, force: bool = False) -> dict[str, Any]:
        if not self.configured:
            return {
                "provider": self.provider_name,
                "configured": False,
                "auth_verified": False,
                "chat_model": self.chat_model,
                "chat_available": False,
                "quota_available": None,
                "error": "ZAI_API_KEY is not configured",
            }
        now = time.monotonic()
        if not force and self._status_cache and now - self._status_cache[0] < 300:
            return self._status_cache[1]
        result: dict[str, Any] = {
            "provider": self.provider_name,
            "configured": True,
            "auth_verified": False,
            "chat_model": self.chat_model,
            "chat_available": False,
            "quota_available": None,
        }
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                response = await client.get(f"{self.base_url}/models", headers=self._headers())
            response.raise_for_status()
            result["auth_verified"] = True
            result["models_endpoint"] = True
            model_ids = {str(model.get("id")) for model in response.json().get("data", [])}
            result["models_count"] = len(model_ids)
            result["chat_available"] = self.chat_model in model_ids
            result["chat_request_allowed"] = True
            result["model_catalog_match"] = result["chat_available"]
            if self._live_model_verified:
                result["chat_available"] = True
                result["model_verification"] = "successful_live_completion"
            if not result["chat_available"]:
                result["chat_error"] = "Configured Z.AI chat model was not returned by /models"
            # Z.AI's public model list does not expose account balance/quota.
            result["quota_status"] = "not_reported_by_models_endpoint"
        except httpx.HTTPStatusError as exc:
            result["models_endpoint"] = False
            if exc.response.status_code in {401, 403}:
                result["auth_error"] = "Z.AI credentials were not accepted"
            else:
                result["error"] = f"Z.AI provider check failed: HTTP {exc.response.status_code}"
        except Exception as exc:
            result["models_endpoint"] = False
            result["error"] = f"Z.AI provider check failed: {type(exc).__name__}"
        self._status_cache = (now, result)
        return result

    async def chat(self, messages: list[dict[str, Any]]) -> str:
        result = await super().chat(messages)
        self._live_model_verified = True
        self._status_cache = None
        return result


class CatalogChatClient(DeepSeekClient):
    """Generic OpenAI-compatible chat provider with catalog validation."""

    def __init__(self, provider_name: str, env_prefix: str, default_base_url: str, default_model: str) -> None:
        self.provider_name = provider_name
        self.env_prefix = env_prefix
        self.base_url = os.getenv(f"{env_prefix}_BASE_URL", default_base_url).rstrip("/")
        self.api_key = os.getenv(f"{env_prefix}_API_KEY", "").strip()
        self.chat_model = os.getenv(f"{env_prefix}_CHAT_MODEL", default_model)
        self.embedding_model = ""
        self.max_retries = self._bounded_int(f"{env_prefix}_MAX_RETRIES", self._bounded_int("OPENROUTER_MAX_RETRIES", 2, 0, 5), 0, 5)
        self.retry_base_seconds = self._bounded_float(f"{env_prefix}_RETRY_BASE_SECONDS", self._bounded_float("OPENROUTER_RETRY_BASE_SECONDS", 1.0, 0.1, 10.0), 0.1, 10.0)
        self.retry_max_seconds = self._bounded_float(f"{env_prefix}_RETRY_MAX_SECONDS", self._bounded_float("OPENROUTER_RETRY_MAX_SECONDS", 20.0, 1.0, 60.0), 1.0, 60.0)
        self.chat_timeout_seconds = self._bounded_float(f"{env_prefix}_CHAT_TIMEOUT_SECONDS", self._bounded_float("OPENROUTER_CHAT_TIMEOUT_SECONDS", 45.0, 5.0, 180.0), 5.0, 180.0)
        self.embedding_timeout_seconds = 90.0
        self._status_cache: tuple[float, dict[str, Any]] | None = None
        self.last_request_error: str | None = None
        self._openai_client: AsyncOpenAI | None = None

    def _safe_error(self, exc: Exception, attempts: int) -> str:
        status = self._exception_status(exc)
        name = self.provider_name.upper() if self.provider_name != "gemini" else "Gemini"
        if status == 401:
            return f"{name} authentication failed"
        if status in {402, 403}:
            return f"{name} request was not authorized or has insufficient quota"
        if status == 429:
            return f"HTTP 429 from {name} after {attempts} attempt(s)"
        if status in {408, 500, 502, 503, 504}:
            return f"{name} temporarily unavailable after {attempts} attempt(s)"
        if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
            return f"{name} request timed out"
        if status is not None:
            return f"{name} request rejected (HTTP {status})"
        return f"{name} request failed: {type(exc).__name__}"

    @staticmethod
    def _normalized_model_ids(rows: list[Any]) -> set[str]:
        ids: set[str] = set()
        for row in rows:
            if not isinstance(row, dict):
                continue
            model_id = str(row.get("id") or row.get("name") or "")
            if model_id.startswith("models/"):
                ids.add(model_id[7:])
            ids.add(model_id)
        return ids

    async def status(self, force: bool = False) -> dict[str, Any]:
        if not self.configured:
            return {
                "provider": self.provider_name,
                "configured": False,
                "auth_verified": False,
                "chat_model": self.chat_model,
                "chat_available": False,
                "quota_available": None,
                "error": f"{self.env_prefix}_API_KEY is not configured",
            }
        now = time.monotonic()
        if not force and self._status_cache and now - self._status_cache[0] < 300:
            return self._status_cache[1]
        result: dict[str, Any] = {
            "provider": self.provider_name,
            "configured": True,
            "auth_verified": False,
            "chat_model": self.chat_model,
            "chat_available": False,
            "quota_available": None,
        }
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                response = await client.get(f"{self.base_url}/models", headers=self._headers())
            response.raise_for_status()
            result["auth_verified"] = True
            result["models_endpoint"] = True
            rows = response.json().get("data", [])
            model_ids = self._normalized_model_ids(rows)
            result["models_count"] = len(model_ids)
            result["model_catalog_match"] = self.chat_model in model_ids
            result["chat_available"] = result["model_catalog_match"]
            result["chat_request_allowed"] = True
            result["quota_status"] = "not_reported_by_models_endpoint"
            if not result["chat_available"]:
                result["chat_error"] = "Configured chat model was not returned by /models"
        except httpx.HTTPStatusError as exc:
            result["models_endpoint"] = False
            if exc.response.status_code in {401, 403}:
                result["auth_error"] = f"{self.provider_name} credentials were not accepted"
            else:
                result["error"] = f"{self.provider_name} provider check failed: HTTP {exc.response.status_code}"
        except Exception as exc:
            result["models_endpoint"] = False
            result["error"] = f"{self.provider_name} provider check failed: {type(exc).__name__}"
        self._status_cache = (now, result)
        return result


class NVIDIAClient(CatalogChatClient):
    def __init__(self) -> None:
        super().__init__("nvidia", "NVIDIA", "https://integrate.api.nvidia.com/v1", "nvidia/nemotron-3-ultra-550b-a55b")


class GeminiClient(CatalogChatClient):
    def __init__(self) -> None:
        super().__init__("gemini", "GEMINI", "https://generativelanguage.googleapis.com/v1beta/openai", "gemini-3-flash-preview")


class GroqClient(CatalogChatClient):
    def __init__(self) -> None:
        super().__init__("groq", "GROQ", "https://api.groq.com/openai/v1", "openai/gpt-oss-20b")


provider = ProviderClient()
deepseek = DeepSeekClient()
zai = ZAIClient()
nvidia = NVIDIAClient()
gemini = GeminiClient()
groq = GroqClient()


FALLBACK_CHAT_CLIENTS = [nvidia, gemini, groq, zai]
EXPLICIT_CHAT_CLIENTS = {
    "nvidia": nvidia,
    "gemini": gemini,
    "groq": groq,
    "zai": zai,
    "deepseek": deepseek,
    "openrouter": provider,
}


def active_chat_client() -> ProviderClient:
    configured_provider = os.getenv("CHAT_PROVIDER", "auto").strip().lower()
    if configured_provider in EXPLICIT_CHAT_CLIENTS:
        return EXPLICIT_CHAT_CLIENTS[configured_provider]
    for client in FALLBACK_CHAT_CLIENTS:
        if client.configured:
            return client
    return FALLBACK_CHAT_CLIENTS[0]


def chat_client_candidates() -> list[ProviderClient]:
    configured_provider = os.getenv("CHAT_PROVIDER", "auto").strip().lower()
    if configured_provider in EXPLICIT_CHAT_CLIENTS:
        return [EXPLICIT_CHAT_CLIENTS[configured_provider]]
    return list(FALLBACK_CHAT_CLIENTS)
vector_store = QdrantStore(ROOT)


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=4000)
    textbook_id: str = "ap-class-x-maths"
    chapter_id: str | None = None
    lesson_id: str | None = None
    exercise_number: str | None = None
    conversation: list[dict[str, str]] = Field(default_factory=list)


class TextbookIndex:
    def __init__(self, path: Path):
        self.path = path
        self.pages: list[dict[str, Any]] = []
        self.lessons: dict[str, list[dict[str, Any]]] = {}
        self.exercises: dict[str, list[dict[str, Any]]] = {}
        self.questions: dict[str, list[dict[str, Any]]] = {}
        self.chunks: list[dict[str, Any]] = []
        self.ocr_pages = 0
        self.loaded = False
        self.error: str | None = None
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            self.loaded = False
            self.error = f"Textbook PDF not found: {self.path}"
            return
        doc = fitz.open(self.path)
        extracted_pages: list[str] | None = None
        # This edition contains a few legacy embedded fonts that PyMuPDF maps to
        # control characters. Poppler's text extractor handles those glyph maps
        # better; PyMuPDF remains the fallback for deployments without Poppler.
        if shutil.which("pdftotext"):
            try:
                result = subprocess.run(["pdftotext", "-layout", str(self.path), "-"], check=True, capture_output=True, text=True)
                extracted_pages = result.stdout.split("\f")
            except (OSError, subprocess.CalledProcessError, UnicodeError):
                extracted_pages = None
        for pdf_page, page in enumerate(doc, start=1):
            text = extracted_pages[pdf_page - 1] if extracted_pages and pdf_page - 1 < len(extracted_pages) else page.get_text("text")
            if len(re.sub(r"[\x00-\x1f\s]", "", text)) < 20:
                text = self._ocr_page(page, text)
            self.pages.append({
                "pdf_page_number": pdf_page,
                "printed_page_number": pdf_page - PDF_OFFSET if pdf_page > PDF_OFFSET else None,
                "text": text,
            })
        self._discover_structure()
        self._build_chunks()
        self.loaded = True
        self.error = None

    def _ocr_page(self, page: fitz.Page, current_text: str) -> str:
        """OCR only pages with no usable text layer; never silently invents text."""
        try:
            import pytesseract
            from PIL import Image
            from io import BytesIO

            pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
            image = Image.open(BytesIO(pixmap.tobytes("png")))
            text = pytesseract.image_to_string(image).strip()
            if text:
                self.ocr_pages += 1
                return text
        except (ImportError, OSError, RuntimeError):
            pass
        return current_text

    def _chapter_for_printed_page(self, printed: int | None) -> tuple[str, str] | None:
        if printed is None:
            return None
        for number, title, start, end in CHAPTERS:
            if start <= printed <= end:
                return number, title
        return None

    def _discover_structure(self) -> None:
        for number, title, start, end in CHAPTERS:
            chapter_id = f"chapter-{number}"
            start_pdf = start + PDF_OFFSET
            end_pdf = end + PDF_OFFSET
            chapter_pages = self.pages[max(0, start_pdf - 1):end_pdf]
            lesson_matches: list[tuple[str, str, int]] = []
            pattern = re.compile(rf"^\s*{int(number)}\.(\d+)\s+(.+?)\s*$", re.I)
            for page in chapter_pages:
                for line in page["text"].splitlines():
                    line_clean = clean(line)
                    match = pattern.match(line_clean)
                    if match and len(match.group(2)) >= 3:
                        lesson_matches.append((f"{number}.{match.group(1)}", clean(match.group(2)), page["pdf_page_number"]))
            unique_lessons: list[tuple[str, str, int]] = []
            seen: set[str] = set()
            for item in lesson_matches:
                if item[0] not in seen:
                    seen.add(item[0])
                    unique_lessons.append(item)
            if not unique_lessons:
                unique_lessons = [(number, title, start_pdf)]
            lesson_rows = []
            for idx, (lesson_number, lesson_title, lesson_pdf_page) in enumerate(unique_lessons):
                lesson_id = f"lesson-{lesson_number.replace('.', '-') }"
                lesson_rows.append({"id": lesson_id, "number": lesson_number, "title": lesson_title, "pdf_page_number": lesson_pdf_page})
                next_page = unique_lessons[idx + 1][2] if idx + 1 < len(unique_lessons) else end_pdf + 1
                self._discover_exercises(chapter_id, title, lesson_id, lesson_title, lesson_number, lesson_pdf_page, next_page, end_pdf)
            self.lessons[chapter_id] = lesson_rows

    def _discover_exercises(self, chapter_id: str, chapter_title: str, lesson_id: str, lesson_title: str, lesson_number: str, start_pdf: int, next_pdf: int, chapter_end: int) -> None:
        end_pdf = min(next_pdf - 1, chapter_end)
        block = "\n".join(p["text"] for p in self.pages[start_pdf - 1:end_pdf])
        matches = list(re.finditer(r"(?im)^\s*E\s*XERCISE\s*[-–:]\s*([0-9.]+)", block))
        rows = []
        for idx, match in enumerate(matches):
            exercise_number = match.group(1).strip(".")
            exercise_id = f"{lesson_id}-exercise-{exercise_number.replace('.', '-') }"
            excerpt_start = match.start()
            excerpt_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(block)
            exercise_text = block[excerpt_start:excerpt_end]
            page_number = self._page_for_offset(start_pdf, exercise_text, block)
            questions = self._extract_questions(exercise_id, exercise_number, exercise_text, page_number)
            for question in questions:
                question["chapter_number"] = chapter_id.rsplit("-", 1)[-1]
                question["chapter"] = chapter_title
                question["chapter_id"] = chapter_id
                question["lesson_number"] = lesson_number
                question["lesson"] = lesson_title
                question["lesson_id"] = lesson_id
                question["pdf_page_number"] = self._locate_question_page(question["text"], page_number)
            self.questions[exercise_id] = questions
            rows.append({"id": exercise_id, "number": exercise_number, "title": f"Exercise {exercise_number}", "question_count": len(questions), "pdf_page_number": page_number})
        self.exercises[lesson_id] = rows

    def _page_for_offset(self, start_pdf: int, excerpt: str, block: str) -> int:
        prefix_len = max(0, block.find(excerpt))
        consumed = 0
        for page in self.pages[start_pdf - 1:]:
            consumed += len(page["text"]) + 1
            if consumed >= prefix_len:
                return page["pdf_page_number"]
        return start_pdf

    def _extract_questions(self, exercise_id: str, exercise_number: str, text: str, page_number: int) -> list[dict[str, Any]]:
        starts = list(re.finditer(r"(?m)^\s*(\d+)\.\s+", text))
        questions = []
        for idx, match in enumerate(starts):
            number = match.group(1)
            end = starts[idx + 1].start() if idx + 1 < len(starts) else len(text)
            body = clean(text[match.start():end])
            if len(body) < 8 or number == "0":
                continue
            questions.append({
                "id": f"{exercise_id}-question-{number}-{idx + 1}",
                "number": number,
                "text": body[:1000],
                "pdf_page_number": page_number,
                "exercise": exercise_number,
            })
        return questions

    def _locate_question_page(self, question_text: str, fallback: int) -> int:
        tokens = [token for token in re.findall(r"[a-z0-9]+", question_text.lower()) if len(token) > 2][:12]
        if len(tokens) < 4:
            return fallback
        start = max(1, fallback - 3)
        end = min(len(self.pages), fallback + 4)
        best_page, best_score = fallback, 0
        for page in self.pages[start - 1:end]:
            haystack = set(re.findall(r"[a-z0-9]+", page["text"].lower()))
            score = sum(token in haystack for token in tokens)
            if score > best_score:
                best_page, best_score = page["pdf_page_number"], score
        return best_page if best_score >= 4 else fallback

    def _lesson_for_page(self, chapter_id: str, pdf_page_number: int) -> dict[str, Any] | None:
        rows = self.lessons.get(chapter_id, [])
        selected = None
        for row in rows:
            if row["pdf_page_number"] <= pdf_page_number:
                selected = row
        return selected

    def _build_chunks(self) -> None:
        self.chunks = []
        for page in self.pages:
            printed = page["printed_page_number"]
            chapter = self._chapter_for_printed_page(printed)
            if printed is None or chapter is None:
                continue
            chapter_id = f"chapter-{chapter[0]}"
            lesson = self._lesson_for_page(chapter_id, page["pdf_page_number"])
            metadata = {
                "textbook_id": "ap-class-x-maths",
                "textbook_name": "AP Board Class X Mathematics",
                "class": "Class X",
                "subject": "Mathematics",
                "chapter_number": chapter[0],
                "chapter": chapter[1],
                "chapter_id": chapter_id,
                "lesson_number": lesson["number"] if lesson else None,
                "lesson": lesson["title"] if lesson else None,
                "lesson_id": lesson["id"] if lesson else None,
                "exercise_number": None,
                "exercise": None,
                "question_number": None,
                "extracted_question_text": None,
                "supporting_context": None,
                "pdf_page_number": page["pdf_page_number"],
                "printed_page_number": printed,
                "source_pdf": self.path.name,
            }
            self.chunks.append({"chunk_id": hashlib.sha1(f"page:{page['pdf_page_number']}".encode()).hexdigest()[:16], "chunk_type": "page", "text": clean(page["text"]), **metadata})
        for exercise_questions in self.questions.values():
            for question in exercise_questions:
                page_text = self.pages[question["pdf_page_number"] - 1]["text"] if 0 < question["pdf_page_number"] <= len(self.pages) else ""
                supporting_context = clean(page_text)[:2200]
                printed = question["pdf_page_number"] - PDF_OFFSET if question["pdf_page_number"] > PDF_OFFSET else None
                self.chunks.append({
                    "chunk_id": hashlib.sha1(
                        f"{question.get('chapter_id')}:{question.get('lesson_id')}:{question.get('exercise')}:{question.get('number')}:{question.get('pdf_page_number')}:{question['text']}".encode("utf-8")
                    ).hexdigest()[:16],
                    "chunk_type": "question",
                    "text": f"Question:\n{question['text']}\n\nSupporting textbook context:\n{supporting_context}",
                    "textbook_id": "ap-class-x-maths",
                    "textbook_name": "AP Board Class X Mathematics",
                    "class": "Class X",
                    "subject": "Mathematics",
                    "chapter_number": question.get("chapter_number"),
                    "chapter": question.get("chapter"),
                    "chapter_id": question.get("chapter_id"),
                    "lesson_number": question.get("lesson_number"),
                    "lesson": question.get("lesson"),
                    "lesson_id": question.get("lesson_id"),
                    "exercise_number": question.get("exercise"),
                    "exercise": question.get("exercise"),
                    "question_number": question.get("number"),
                    "extracted_question_text": question["text"],
                    "supporting_context": supporting_context,
                    "pdf_page_number": question["pdf_page_number"],
                    "printed_page_number": printed,
                    "source_pdf": self.path.name,
                })

    def chapter_rows(self) -> list[dict[str, Any]]:
        return [{"id": f"chapter-{number}", "number": number, "title": title, "start_page": start, "end_page": end, "lesson_count": len(self.lessons.get(f"chapter-{number}", []))} for number, title, start, end in CHAPTERS]

    def search(self, query: str, chapter_id: str | None = None, lesson_id: str | None = None, exercise_number: str | None = None, limit: int = 5) -> list[dict[str, Any]]:
        tokens = {t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 1}
        candidates = []
        for chunk in self.chunks:
            if not chunk["printed_page_number"]:
                continue
            if chapter_id and chunk.get("chapter_id") != chapter_id:
                continue
            if lesson_id and chunk.get("lesson_id") != lesson_id:
                continue
            if exercise_number and chunk.get("exercise_number") != exercise_number:
                continue
            searchable_text = f"{chunk['text']} {chunk.get('supporting_context') or ''}"
            words = set(re.findall(r"[a-z0-9]+", searchable_text.lower()))
            overlap = len(tokens & words)
            phrase_bonus = 3 if query.lower().strip() in searchable_text.lower() else 0
            if overlap or phrase_bonus:
                score = overlap + phrase_bonus
                source_id = source_id_for_page(chunk["pdf_page_number"])
                candidates.append({
                    "chunk_id": chunk["chunk_id"],
                    "source_id": source_id,
                    "score": round(score / max(len(tokens), 1), 3),
                    "textbook_id": chunk["textbook_id"],
                    "textbook_name": chunk["textbook_name"],
                    "class": chunk.get("class"),
                    "subject": chunk.get("subject"),
                    "chapter_number": chunk.get("chapter_number"),
                    "chapter": chunk.get("chapter"),
                    "chapter_id": chunk.get("chapter_id"),
                    "lesson_number": chunk.get("lesson_number"),
                    "lesson": chunk.get("lesson"),
                    "lesson_id": chunk.get("lesson_id"),
                    "exercise_number": chunk.get("exercise_number"),
                    "exercise": chunk.get("exercise"),
                    "question_number": chunk.get("question_number"),
                    "pdf_page_number": chunk["pdf_page_number"],
                    "printed_page_number": chunk["printed_page_number"],
                    "source_pdf": chunk.get("source_pdf"),
                    "excerpt": chunk["text"][:1800],
                })
        candidates.sort(key=lambda x: (-x["score"], x["pdf_page_number"], x["chunk_id"]))
        deduped = []
        seen_sources = set()
        for candidate in candidates:
            if candidate["source_id"] in seen_sources:
                continue
            seen_sources.add(candidate["source_id"])
            deduped.append(candidate)
            if len(deduped) >= limit:
                break
        return deduped

    def source_for_id(self, source_id: str) -> dict[str, Any] | None:
        for page in self.pages:
            if page["printed_page_number"] is None:
                continue
            candidate_id = source_id_for_page(page["pdf_page_number"])
            if candidate_id == source_id:
                chapter = self._chapter_for_printed_page(page["printed_page_number"])
                return {
                    "source_id": source_id,
                    "textbook_id": "ap-class-x-maths",
                    "textbook_name": "AP Board Class X Mathematics",
                    "chapter": chapter[1] if chapter else None,
                    "chapter_id": f"chapter-{chapter[0]}" if chapter else None,
                    "pdf_page_number": page["pdf_page_number"],
                    "printed_page_number": page["printed_page_number"],
                    "excerpt": clean(page["text"])[:1800],
                }
        return None


def local_math_answer(question: str) -> tuple[str, bool]:
    """Provide a transparent local answer only for a simple expression."""
    candidate = question.strip().rstrip("?").replace("^", "**")
    if not re.fullmatch(r"[0-9+\-*/().%\s*=xX]+", candidate):
        return "I found the relevant textbook pages, but a teacher-style generated explanation was not available in this run. The cited pages are shown below.", False
    try:
        expression = candidate.replace("x", "*").replace("X", "*")
        result = sp.sympify(expression)
        simplified = sp.simplify(result)
        return f"### Local calculation\n\nI evaluated the expression:\n\n`{candidate}`\n\n**Answer:** `{simplified}`\n\nThis is a direct local calculation. Configure OpenRouter for a full teacher-style explanation.", True
    except Exception:
        return "I found the relevant textbook pages, but I could not safely parse this as a simple local calculation. The cited pages are shown below.", False


def verify_answer(question: str, answer: str) -> dict[str, Any]:
    """Verify only a narrow class of expressions; never overstate verification."""
    candidate = question.strip().rstrip("?").replace("^", "**")
    if not re.fullmatch(r"[0-9+\-*/().%\s*=xX]+", candidate):
        return {"status": "not_applicable", "verified": False, "details": "No safe simple expression was detected."}
    try:
        expected = str(sp.simplify(sp.sympify(candidate.replace("x", "*").replace("X", "*"))))
        normalized_answer = answer.replace(" ", "")
        verified = expected.replace(" ", "") in normalized_answer
        return {"status": "verified" if verified else "mismatch", "verified": verified, "details": f"SymPy expected {expected}."}
    except Exception:
        return {"status": "not_run", "verified": False, "details": "The expression could not be safely evaluated."}


index = TextbookIndex(PDF_PATH)
chunk_store = ChunkStore(ROOT)
chunk_persistence = chunk_store.persist(index.chunks)
app = FastAPI(title="AI Tutor Mathematics API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False, allow_methods=["*"], allow_headers=["*"])


@app.get("/api/health")
def health() -> dict[str, Any]:
    chat_client = active_chat_client()
    payload: dict[str, Any] = {
        "status": "ok",
        "textbook_loaded": index.loaded,
        "pages_indexed": len(index.pages),
        "chunks_indexed": len(index.chunks),
        "ocr_pages": index.ocr_pages,
        "openrouter_configured": provider.configured,
        "active_chat_provider": chat_client.provider_name,
        "chat_model": chat_client.chat_model,
        "embedding_model": provider.embedding_model,
        "vector_store": vector_store.status(),
        "persistent_chunks": chunk_store.stats()["chunks"],
    }
    if index.error:
        payload["textbook_error"] = index.error
    return payload


@app.get("/api/provider/status")
async def provider_status(force: bool = False) -> dict[str, Any]:
    chat_client = active_chat_client()
    chat_status = await chat_client.status(force=force)
    return {
        "active_chat_provider": chat_client.provider_name,
        "chat_provider": chat_status,
        "chat_model": chat_client.chat_model,
        "fallback_order": [client.provider_name for client in FALLBACK_CHAT_CLIENTS] + ["local-fallback"],
        "provider_configured": {client.provider_name: client.configured for client in FALLBACK_CHAT_CLIENTS},
        "embedding_provider": provider.provider_name,
        "embedding_model": provider.embedding_model,
        "openrouter_chat_configured": provider.configured,
        "deepseek_chat_configured": deepseek.configured,
    }


@app.get("/api/chunks/status")
def chunks_status() -> dict[str, Any]:
    return {"persistence": chunk_persistence, **chunk_store.stats()}


@app.get("/api/chunks/samples")
def chunk_samples(limit: int = 10) -> list[dict[str, Any]]:
    return chunk_store.samples(limit)


@app.get("/api/vector/status")
def vector_status() -> dict[str, Any]:
    return vector_store.status()


@app.post("/api/vector/reindex")
async def vector_reindex() -> dict[str, Any]:
    if not vector_store.configured:
        raise HTTPException(503, "Qdrant is not configured. Set QDRANT_URL or QDRANT_PATH in the backend environment.")
    status = await provider.status()
    if not status.get("embedding_available"):
        raise HTTPException(503, {"message": "The configured embedding model was not verified as available; no vectors were written.", "provider_status": status})
    batch_size = 32
    written = 0
    try:
        for start in range(0, len(index.chunks), batch_size):
            batch = index.chunks[start:start + batch_size]
            vectors = await provider.embed([chunk["text"] for chunk in batch])
            written += vector_store.upsert(batch, vectors)
    except Exception as exc:
        raise HTTPException(502, f"Embedding or Qdrant indexing failed: {type(exc).__name__}") from exc
    return {"status": "ok", "chunks_written": written, "collection": vector_store.collection, "embedding_model": provider.embedding_model}


async def retrieve_sources(request: AskRequest) -> list[dict[str, Any]]:
    local_sources = index.search(request.question, request.chapter_id, request.lesson_id, request.exercise_number)
    if not vector_store.configured or not vector_store.status().get("collection_exists"):
        return local_sources
    embedding_status = await provider.status()
    if not embedding_status.get("embedding_available"):
        return local_sources
    try:
        vectors = await provider.embed([request.question])
        semantic_sources = vector_store.search(vectors[0], limit=5, chapter_id=request.chapter_id, lesson_id=request.lesson_id, exercise_number=request.exercise_number) if vectors else []
        semantic_ids = {item["source_id"] for item in semantic_sources}
        merged = semantic_sources + [source for source in local_sources if source["source_id"] not in semantic_ids]
        return merged[:5]
    except Exception:
        return local_sources


@app.get("/api/textbooks")
def textbooks() -> list[dict[str, Any]]:
    return [{"id": "ap-class-x-maths", "name": "AP Board Class X Mathematics", "class_name": "Class X", "subject": "Mathematics", "pages": len(index.pages), "pdf_url": "/api/textbooks/ap-class-x-maths/file"}]


@app.get("/api/classes")
def classes() -> list[dict[str, str]]:
    return [{"id": "class-x", "name": "Class X", "subjects": ["Mathematics"]}]


@app.get("/api/chapters/{class_id}")
def chapters(class_id: str) -> list[dict[str, Any]]:
    if class_id not in {"class-x", "ap-class-x-maths"}:
        raise HTTPException(404, "Class not found")
    return index.chapter_rows()


@app.get("/api/lessons/{chapter_id}")
def lessons(chapter_id: str) -> list[dict[str, Any]]:
    return index.lessons.get(chapter_id, [])


@app.get("/api/exercises/{lesson_id}")
def exercises(lesson_id: str) -> list[dict[str, Any]]:
    return index.exercises.get(lesson_id, [])


@app.get("/api/questions/{exercise_id}")
def questions(exercise_id: str) -> list[dict[str, Any]]:
    return index.questions.get(exercise_id, [])


@app.get("/api/search")
def search_textbook(
    q: str = Query(min_length=1, max_length=300),
    limit: int = Query(default=10, ge=1, le=30),
) -> list[dict[str, Any]]:
    """Search the existing textbook index and catalog without creating another index."""
    query = clean(q)
    lowered = query.casefold()
    results: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def add(result: dict[str, Any]) -> None:
        key = (str(result.get("kind", "result")), str(result.get("id", result.get("chunk_id", ""))))
        if key in seen:
            return
        seen.add(key)
        results.append(result)

    # Catalog matches make chapter, lesson and exercise names searchable even
    # when a title does not appear in the page text extracted from the PDF.
    for chapter in index.chapter_rows():
        if lowered in chapter["title"].casefold() or lowered in f"chapter {chapter['number']}".casefold():
            add({"kind": "chapter", **chapter})
    for chapter_id, lesson_rows in index.lessons.items():
        chapter = next((row for row in index.chapter_rows() if row["id"] == chapter_id), None)
        if not chapter:
            continue
        for lesson in lesson_rows:
            if lowered in lesson["title"].casefold() or lowered in lesson["number"].casefold():
                add({
                    "kind": "lesson",
                    **lesson,
                    "chapter_id": chapter_id,
                    "chapter_number": chapter["number"],
                    "chapter": chapter["title"],
                })
            for exercise in index.exercises.get(lesson["id"], []):
                exercise_label = f"exercise {exercise['number']}".casefold()
                if lowered in exercise_label or lowered == exercise["number"].casefold():
                    add({
                        "kind": "exercise",
                        **exercise,
                        "lesson_id": lesson["id"],
                        "lesson_number": lesson["number"],
                        "lesson": lesson["title"],
                        "chapter_id": chapter_id,
                        "chapter_number": chapter["number"],
                        "chapter": chapter["title"],
                    })

    for result in index.search(query, limit=limit):
        enriched = {"kind": "source", **result}
        question = next(
            (
                item
                for item in (index.questions.get(
                    next(
                        (
                            exercise_id
                            for exercise_id, exercise_rows in index.questions.items()
                            if any(
                                row.get("chapter_id") == result.get("chapter_id")
                                and row.get("lesson_id") == result.get("lesson_id")
                                and row.get("exercise") == result.get("exercise_number")
                                and row.get("number") == result.get("question_number")
                                for row in exercise_rows
                            )
                        ),
                        "",
                    )
                ) or [])
                if item.get("number") == result.get("question_number")
            ),
            None,
        )
        if question:
            enriched.update({"kind": "question", "id": question["id"], "question_text": question["text"]})
        add(enriched)
    return results[:limit]


@app.get("/api/sources/{source_id}")
def source(source_id: str) -> dict[str, Any]:
    result = index.source_for_id(source_id)
    if result is None:
        raise HTTPException(404, "Source not found")
    return result


@app.get("/api/textbooks/{textbook_id}/file")
def textbook_file(textbook_id: str):
    if textbook_id != "ap-class-x-maths":
        raise HTTPException(404, "Textbook not found")
    if not PDF_PATH.exists():
        raise HTTPException(404, "Textbook PDF file is not available on the server")
    return FileResponse(PDF_PATH, media_type="application/pdf", filename=PDF_PATH.name)


async def chat_answer(request: AskRequest, sources: list[dict[str, Any]], status: dict[str, Any], chat_client: ProviderClient) -> str | None:
    if not status.get("chat_available") and not status.get("chat_request_allowed"):
        return None
    context = "\n\n".join(f"[Source {s['source_id']} | PDF page {s['pdf_page_number']} | printed page {s['printed_page_number']}]\n{s['excerpt']}" for s in sources)
    prompt = ("You are a patient Class X mathematics teacher. Answer only from the supplied textbook context when the question is textbook-specific. "
              "Explain in simple language, show formulas and steps, and do not invent citations. If the context is insufficient, say so.\n\n"
              f"TEXTBOOK CONTEXT:\n{context}\n\nSTUDENT QUESTION:\n{request.question}")
    messages = [{"role": "system", "content": "You teach mathematics clearly and verify arithmetic before presenting a final answer."}]
    messages.extend(request.conversation[-6:])
    messages.append({"role": "user", "content": prompt})
    try:
        return await chat_client.chat(messages)
    except Exception:
        return None


@app.post("/api/ask")
async def ask(request: AskRequest) -> dict[str, Any]:
    sources = await retrieve_sources(request)
    candidates = chat_client_candidates()
    chat_client = active_chat_client()
    status: dict[str, Any] = {}
    answer: str | None = None
    attempts: list[dict[str, Any]] = []
    for candidate in candidates:
        candidate_status = await candidate.status()
        attempt = {
            "provider": candidate.provider_name,
            "model": candidate.chat_model,
            "configured": candidate.configured,
            "chat_available": candidate_status.get("chat_available"),
            "chat_request_allowed": candidate_status.get("chat_request_allowed"),
        }
        if not candidate.configured:
            attempt["result"] = "not_configured"
            attempts.append(attempt)
            continue
        chat_client = candidate
        status = candidate_status
        answer = await chat_answer(request, sources, candidate_status, candidate)
        if answer is not None:
            attempt["result"] = "succeeded"
            attempts.append(attempt)
            break
        attempt["result"] = "failed"
        attempt["error"] = candidate.last_request_error or "provider error"
        attempts.append(attempt)
    used_provider = answer is not None
    verification = {"status": "not_run", "verified": False, "details": "No answer was generated."}
    if answer is None:
        answer, verified = local_math_answer(request.question)
        verification = verify_answer(request.question, answer)
        if any(item.get("configured") for item in attempts) and not verification["verified"]:
            failures = [f"{item['provider']}: {item.get('error', 'unavailable')}" for item in attempts if item.get("result") == "failed"]
            reason = "No configured chat provider could complete this request"
            if failures:
                reason += f" ({'; '.join(failures)})"
            reason += "; I used the safe local fallback."
            answer = reason + "\n\n" + answer
    else:
        verification = verify_answer(request.question, answer)
    return {
        "answer": answer,
        "verified": verification["verified"],
        "verification": verification,
        "sources": sources,
        "model": chat_client.chat_model if used_provider else "local-fallback",
        "chat_provider": chat_client.provider_name if used_provider else None,
        "provider_status": {key: value for key, value in status.items() if key not in {"error"}},
        "provider_error": chat_client.last_request_error,
        "provider_attempts": attempts,
    }


@app.post("/api/ask-image")
async def ask_image(file: UploadFile = File(...), question: str = "Explain this mathematics question") -> dict[str, Any]:
    vision_model = os.getenv("OPENROUTER_VISION_MODEL")
    if not vision_model or not os.getenv("OPENROUTER_API_KEY"):
        raise HTTPException(501, "Image questions need OPENROUTER_API_KEY and OPENROUTER_VISION_MODEL. The selected text model is not assumed to support images.")
    if file.content_type not in {"image/png", "image/jpeg", "image/webp"}:
        raise HTTPException(415, "Upload a PNG, JPEG, or WebP image.")
    payload = await file.read()
    if len(payload) > 8 * 1024 * 1024:
        raise HTTPException(413, "Image must be 8 MB or smaller.")
    encoded = base64.b64encode(payload).decode()
    data_url = f"data:{file.content_type};base64,{encoded}"
    base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
    headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "Content-Type": "application/json"}
    body = {"model": vision_model, "messages": [{"role": "user", "content": [{"type": "text", "text": question}, {"type": "image_url", "image_url": {"url": data_url}}]}]}
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(f"{base_url}/chat/completions", headers=headers, json=body)
        response.raise_for_status()
        return {"answer": response.json()["choices"][0]["message"]["content"], "sources": []}
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Vision provider error: {type(exc).__name__}") from exc


if FRONTEND_PATH.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_PATH, html=True), name="frontend")
