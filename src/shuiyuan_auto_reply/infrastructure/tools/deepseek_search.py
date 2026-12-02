"""Client for DeepSeek's standalone Search & Fetch HTTP API."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

import httpx

DEEPSEEK_SEARCH_BASE_URL = "https://api.deepseek.com"
MAX_SEARCH_QUERY_CHARS = 128
MAX_SEARCH_COUNT = 50
MAX_FETCH_URL_CHARS = 8192


class DeepSeekSearchError(Exception):
    """Structured error raised for DeepSeek Search / Fetch API failures."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "search_error",
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.retryable = retryable


class DeepSeekSearchClient:
    """Async client for ``POST /v1/tools/search`` and ``POST /v1/tools/fetch``."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = DEEPSEEK_SEARCH_BASE_URL,
        *,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.base_url = (base_url or DEEPSEEK_SEARCH_BASE_URL).strip().rstrip("/")
        self.timeout = float(timeout)
        self._transport = transport

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise DeepSeekSearchError(
                "未配置官方 DEEPSEEK_API_KEY，无法调用 DeepSeek 搜索或网页抓取接口",
                code="missing_api_key",
                retryable=False,
            )
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    @staticmethod
    def _error_from_response(response: httpx.Response) -> DeepSeekSearchError:
        status = response.status_code
        message = f"DeepSeek API 返回 HTTP {status}"
        code = f"http_{status}"
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict):
                if error.get("message"):
                    message = str(error["message"])
                if error.get("code"):
                    code = str(error["code"])
            elif payload.get("message"):
                message = str(payload["message"])
        retryable = status in {408, 429} or status >= 500
        return DeepSeekSearchError(
            message,
            code=code,
            status_code=status,
            retryable=retryable,
        )

    async def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        headers = self._headers()
        url = f"{self.base_url}{path}"
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout, transport=self._transport
            ) as client:
                response = await client.post(url, headers=headers, json=body)
        except httpx.TimeoutException as exc:
            raise DeepSeekSearchError(
                f"DeepSeek 工具请求超时: {exc}",
                code="timeout",
                retryable=True,
            ) from exc
        except httpx.HTTPError as exc:
            raise DeepSeekSearchError(
                f"DeepSeek 工具网络请求失败: {exc}",
                code="network_error",
                retryable=True,
            ) from exc

        if response.status_code >= 400:
            raise self._error_from_response(response)
        try:
            data = response.json()
        except ValueError as exc:
            raise DeepSeekSearchError(
                "DeepSeek 工具返回了无效的 JSON 响应",
                code="invalid_response",
                status_code=response.status_code,
                retryable=False,
            ) from exc
        if not isinstance(data, dict):
            raise DeepSeekSearchError(
                "DeepSeek 工具返回了非对象响应",
                code="invalid_response",
                status_code=response.status_code,
                retryable=False,
            )
        return data

    async def search(
        self,
        query: str,
        *,
        count: int = 10,
        ori_question: str | None = None,
        need_content: bool = False,
    ) -> dict[str, Any]:
        normalized_query = str(query or "").strip()
        if not normalized_query:
            raise ValueError("query must not be empty")
        if len(normalized_query) > MAX_SEARCH_QUERY_CHARS:
            raise ValueError(
                f"query must be at most {MAX_SEARCH_QUERY_CHARS} characters"
            )
        if not 1 <= count <= MAX_SEARCH_COUNT:
            raise ValueError(f"count must be between 1 and {MAX_SEARCH_COUNT}")

        body: dict[str, Any] = {
            "query": normalized_query,
            "count": int(count),
            "need_content": bool(need_content),
        }
        if ori_question is not None:
            normalized_question = str(ori_question).strip()
            if normalized_question:
                body["ori_question"] = normalized_question[:MAX_SEARCH_QUERY_CHARS]

        data = await self._post("/v1/tools/search", body)
        results = data.get("results") or []
        if not isinstance(results, list):
            results = []
        return {"results": results}

    async def fetch(self, url: str) -> dict[str, Any]:
        normalized_url = str(url or "").strip()
        if not normalized_url:
            raise ValueError("url must not be empty")
        if len(normalized_url) > MAX_FETCH_URL_CHARS:
            raise ValueError(f"url must be at most {MAX_FETCH_URL_CHARS} characters")
        parsed = urlparse(normalized_url)
        if (
            parsed.scheme.lower() not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
        ):
            raise ValueError("url must be a valid http/https URL without credentials")

        data = await self._post("/v1/tools/fetch", {"url": normalized_url})
        return {
            "url": normalized_url,
            "title": str(data.get("title") or ""),
            "content": str(data.get("content") or ""),
        }
