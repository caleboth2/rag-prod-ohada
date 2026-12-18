import asyncio
import copy
import json
import logging
import math
from typing import Any, TypeVar

import httpx
from openai import AsyncOpenAI, RateLimitError
from pydantic import BaseModel

from src.core.config import Settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def _enforce_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Rend le schéma JSON conforme au mode strict (Groq/OpenAI) sans blocage sur minLength."""

    def _visit(node: Any) -> Any:
        if isinstance(node, dict):
            node.pop("minLength", None)
            node.pop("maxLength", None)
            if node.get("type") == "object":
                node["additionalProperties"] = False
                props = node.get("properties")
                if isinstance(props, dict):
                    node["required"] = list(props.keys())
            for value in node.values():
                _visit(value)
        elif isinstance(node, list):
            for item in node:
                _visit(item)
        return node

    return _visit(copy.deepcopy(schema))


class RerankResult(BaseModel):
    index: int
    score: float


class IndustrialInferenceClient:
    """
    Client d'inférence unifié pour architectures de production :
    - LLM : vLLM, SGLang, TGI, Groq, OpenRouter, OpenAI (/v1/chat/completions)
    - Embeddings : vLLM, Hugging Face TEI, Infinity, Gemini, OpenAI (/v1/embeddings)
    - Reranker : HF TEI ('tei'), vLLM/Jina/Cohere ('standard') ou FastEmbed ONNX ('local')
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._local_reranker: Any = None
        self.llm_client = AsyncOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout=httpx.Timeout(60.0, connect=5.0),
            max_retries=2,
        )
        self.embed_client = AsyncOpenAI(
            base_url=settings.embedding_base_url,
            api_key=settings.embedding_api_key,
            timeout=httpx.Timeout(30.0, connect=5.0),
            max_retries=1,
        )
        self.http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(20.0, connect=5.0),
            headers={"Authorization": f"Bearer {settings.reranker_api_key}"},
        )

    def _resolve_reranker_provider(self) -> str:
        """Détermine le contrat /rerank actif ('local', 'tei' ou 'standard')."""
        configured = self.settings.reranker_provider.strip().lower()
        base_url = self.settings.reranker_base_url.strip().lower()

        if configured == "local" or base_url == "local":
            return "local"
        if configured == "tei":
            return "tei"
        if configured == "standard":
            return "standard"
        # Mode 'auto' : bascule sur TEI si l'URL mentionne explicitement 'tei'
        if "tei" in base_url:
            return "tei"
        return "standard"

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Vectorise une liste de textes via /v1/embeddings avec gestion des quotas cloud."""
        if not texts:
            return []

        cleaned = [text.replace("\n", " ").strip() for text in texts]
        is_gemini = "googleapis.com" in self.settings.embedding_base_url

        max_attempts = 5
        for attempt in range(1, max_attempts + 1):
            try:
                response = await self.embed_client.embeddings.create(
                    model=self.settings.embedding_model,
                    input=cleaned,
                    encoding_format="float",
                )
                # Cadence les lots Gemini (100/min) sans ralentir l'unitaire
                if is_gemini and len(cleaned) > 1:
                    await asyncio.sleep(len(cleaned) * 0.75)

                sorted_items = sorted(
                    response.data,
                    key=lambda item: item.index if item.index is not None else 0,
                )
                return [item.embedding for item in sorted_items]
            except RateLimitError as exc:
                err_msg = str(exc).lower()
                if "perday" in err_msg or "per day" in err_msg:
                    logger.error("Quota journalier Gemini (1000/jour) épuisé.")
                    raise
                if attempt == max_attempts:
                    raise
                wait_seconds = 62.0
                logger.warning(
                    "Quota /embeddings atteint (429). Pause de %.0fs (%d/%d)...",
                    wait_seconds,
                    attempt,
                    max_attempts,
                )
                await asyncio.sleep(wait_seconds)

        raise RuntimeError("Échec inattendu lors de la vectorisation.")

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[T],
    ) -> T:
        """
        Génère une réponse JSON contrainte par un schéma Pydantic via le contrat standard
        response_format (compatible vLLM v0.12+, SGLang, OpenAI, Groq, OpenRouter).
        """
        json_schema = _enforce_strict_schema(response_schema.model_json_schema())

        request_kwargs: dict[str, Any] = {
            "model": self.settings.llm_model,
            "temperature": self.settings.llm_temperature,
            "max_tokens": self.settings.llm_max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": response_schema.__name__,
                    "schema": json_schema,
                    "strict": True,
                },
            },
        }

        if "gpt-oss" in self.settings.llm_model.lower():
            request_kwargs["reasoning_effort"] = "low"

        for attempt in range(1, 5):
            try:
                response = await self.llm_client.chat.completions.create(**request_kwargs)
                break
            except RateLimitError as exc:
                if "per day" in str(exc).lower() or attempt == 4:
                    raise
                logger.warning("Quota TPM Groq atteint (429). Pause de 30s (%d/4)...", attempt)
                await asyncio.sleep(30.0)

        raw_content = response.choices[0].message.content
        if not raw_content:
            raise ValueError("Réponse vide reçue depuis le serveur LLM.")

        cleaned_json = raw_content.strip()
        if cleaned_json.startswith("```"):
            cleaned_json = cleaned_json.strip("`").removeprefix("json").strip()

        parsed_data = json.loads(cleaned_json)
        if (
            isinstance(parsed_data, dict)
            and parsed_data.get("confidence_status") == "insufficient_context"
            and not str(parsed_data.get("answer", "")).strip()
        ):
            parsed_data["answer"] = "Information non présente dans les documents fournis."

        return response_schema.model_validate(parsed_data)

    async def rerank(
        self,
        query: str,
        documents: list[str],
        top_n: int = 5,
    ) -> list[RerankResult]:
        """
        Réordonne les candidats via :
        - FastEmbed ONNX ('local')
        - Hugging Face TEI /rerank ('tei' : champ 'texts' + 'truncate')
        - vLLM / Jina / Cohere /rerank ('standard' : champs 'model', 'documents', 'top_n')
        """
        if not documents:
            return []

        provider = self._resolve_reranker_provider()
        safe_docs = [doc if doc.strip() else " " for doc in documents]

        if provider == "local":
            if self._local_reranker is None:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                self._local_reranker = TextCrossEncoder(
                    model_name=self.settings.reranker_model
                )

            raw_scores = await asyncio.to_thread(
                lambda: list(self._local_reranker.rerank(query, safe_docs))
            )
            parsed = [
                RerankResult(
                    index=idx,
                    score=1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, float(logit))))),
                )
                for idx, logit in enumerate(raw_scores)
            ]
            parsed.sort(key=lambda r: r.score, reverse=True)
            return parsed[:top_n]

        if provider == "tei":
            payload: dict[str, Any] = {
                "query": query,
                "texts": safe_docs,
                "truncate": True,
            }
        else:
            model_name = self.settings.reranker_model
            if "jina.ai" in self.settings.reranker_base_url:
                model_name = model_name.removeprefix("jinaai/")
            payload = {
                "model": model_name,
                "query": query,
                "documents": safe_docs,
                "top_n": min(top_n, len(safe_docs)),
            }

        response = await self.http_client.post(
            self.settings.reranker_base_url,
            json=payload,
        )
        if response.is_error:
            logger.error("Erreur Reranker (%d) : %s", response.status_code, response.text)
        response.raise_for_status()
        data = response.json()

        raw_results = data if isinstance(data, list) else data.get("results", [])
        parsed = [
            RerankResult(
                index=item["index"],
                score=float(
                    item["score"]
                    if "score" in item and item["score"] is not None
                    else item.get("relevance_score", 0.0)
                ),
            )
            for item in raw_results
        ]
        parsed.sort(key=lambda r: r.score, reverse=True)
        return parsed[:top_n]

    async def close(self) -> None:
        await self.llm_client.close()
        await self.embed_client.close()
        await self.http_client.aclose()

    async def __aenter__(self) -> "IndustrialInferenceClient":
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()
