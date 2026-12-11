from __future__ import annotations

from typing import Any

import httpx

from .config import Settings
from .model_proxy import Forbidden, UpstreamError
from .registry import Registry
from .tokens import Principal


class RerankForwarder:
    """Forward a rerank request to the TEI reranker (`POST /rerank`)."""

    def __init__(self, settings: Settings, registry: Registry,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.settings = settings
        self.registry = registry
        self._transport = transport

    async def forward(self, body: dict[str, Any], principal: Principal,
                      incoming: dict[str, str]) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise UpstreamError("invalid_request", 400)
        if not principal.has_scope("model"):
            raise Forbidden("scope_required:model")
        model = body.get("model")
        if not isinstance(model, str) or not model:
            raise UpstreamError("invalid_model", 400)
        if not principal.model_allowed(model):
            raise Forbidden("model_not_allowed")

        query = body.get("query")
        if not isinstance(query, str) or not query.strip():
            raise UpstreamError("invalid_query", 400)
        documents = body.get("documents") or body.get("texts")
        if not isinstance(documents, list) or not documents:
            raise UpstreamError("invalid_documents", 400)
        texts = []
        for item in documents:
            if isinstance(item, str):
                texts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                texts.append(item["text"])
            else:
                raise UpstreamError("invalid_documents", 400)
        top_n = body.get("top_n")
        if top_n is not None and (not isinstance(top_n, int) or top_n < 1):
            raise UpstreamError("invalid_top_n", 400)

        results = await self.rank(model, query, texts, top_n)
        return {"object": "rerank", "model": model,
                "results": [{"index": r["index"], "relevance_score": r["relevance_score"]}
                            for r in results]}

    async def rank(self, model: str, query: str, texts: list[str],
                   top_n: int | None = None) -> list[dict[str, Any]]:
        """Rank `texts` against `query`; returns results incl. document text."""
        base = self.registry.resolve_rerank(model)
        timeout = httpx.Timeout(connect=self.settings.connect_timeout,
                                read=self.settings.request_timeout, write=60.0, pool=10.0)
        payload = {"query": query, "texts": texts}
        try:
            async with httpx.AsyncClient(timeout=timeout, transport=self._transport) as client:
                response = await client.post(base.rstrip("/") + "/rerank", json=payload)
        except httpx.HTTPError as exc:
            raise UpstreamError("rerank_unavailable", 502) from exc
        if response.status_code != 200:
            raise UpstreamError("rerank_unavailable", 502)
        try:
            data = response.json()
        except ValueError as exc:
            raise UpstreamError("rerank_invalid_response", 502) from exc
        items = data.get("results") if isinstance(data, dict) else data
        if not isinstance(items, list):
            raise UpstreamError("rerank_invalid_response", 502)
        results = []
        for item in items:
            if not isinstance(item, dict):
                continue
            score = item.get("score", item.get("relevance_score"))
            index = item.get("index")
            if isinstance(index, int) and isinstance(score, (int, float)):
                results.append({"index": index, "relevance_score": float(score),
                                "document": texts[index] if 0 <= index < len(texts) else None})
        results.sort(key=lambda r: r["relevance_score"], reverse=True)
        if isinstance(top_n, int):
            results = results[:top_n]
        return results
