import asyncio
import logging
import uuid
from typing import Any

from fastembed import SparseTextEmbedding
from qdrant_client import AsyncQdrantClient, models

from src.core.config import Settings
from src.core.inference import IndustrialInferenceClient
from src.ingestion.models import DocumentChunk

logger = logging.getLogger(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


def _to_point_id(raw_id: str) -> str:
    """Génère un UUIDv5 déterministe pour garantir l'idempotence de l'upsert."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, raw_id))


def _chunk_point_id(chunk: DocumentChunk) -> str:
    """Calcule l'ID Qdrant exact d'un chunk (compatible avec les points déjà indexés)."""
    raw_id = (
        getattr(chunk, "content_hash", None)
        or getattr(chunk, "chunk_id", None)
        or f"{chunk.doc_name}:{chunk.page_number}:{chunk.text[:32]}"
    )
    return _to_point_id(str(raw_id))


class OhadaVectorStore:
    """Gestionnaire asynchrone de collection hybride Qdrant (Dense + BM25 Sparse)."""

    def __init__(
        self,
        settings: Settings,
        inference_client: IndustrialInferenceClient,
        qdrant_client: AsyncQdrantClient | None = None,
        sparse_embedder: Any | None = None,
    ) -> None:
        self.settings = settings
        self.inference_client = inference_client
        self.collection_name = settings.qdrant_collection
        self.client = (
            qdrant_client
            if qdrant_client is not None
            else AsyncQdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key or None,
                check_compatibility=False,
            )
        )
        self._sparse_embedder = sparse_embedder

    @property
    def sparse_embedder(self) -> Any:
        if self._sparse_embedder is None:
            self._sparse_embedder = SparseTextEmbedding(model_name="Qdrant/bm25")
        return self._sparse_embedder

    def _compute_sparse_vectors(self, texts: list[str]) -> list[models.SparseVector]:
        """Calcule les vecteurs creux BM25 sur CPU via FastEmbed."""
        if not texts:
            return []
        sparse_vectors: list[models.SparseVector] = []
        for embedding in self.sparse_embedder.embed(texts):
            sparse_vectors.append(
                models.SparseVector(
                    indices=embedding.indices.tolist(),
                    values=embedding.values.tolist(),
                )
            )
        return sparse_vectors

    async def ensure_collection(self, vector_size: int | None = None) -> None:
        """Crée la collection hybride Qdrant (vecteurs denses + sparse BM25) et ses index."""
        if await self.client.collection_exists(self.collection_name):
            return

        dim = vector_size or self.settings.embedding_dimensions
        logger.info(
            "Création de la collection hybride '%s' (dim=%d)...",
            self.collection_name,
            dim,
        )
        await self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=dim,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )
        await self.client.create_payload_index(
            collection_name=self.collection_name,
            field_name="doc_name",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        await self.client.create_payload_index(
            collection_name=self.collection_name,
            field_name="page_number",
            field_schema=models.PayloadSchemaType.INTEGER,
        )

    async def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        batch_size: int = 50,
        skip_existing: bool = True,
        delay_seconds: float = 0.0,
    ) -> int:
        """Vectorise (Dense + BM25) et insère les chunks dans Qdrant par lots."""
        if not chunks:
            return 0

        total_upserted = 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]

            if skip_existing:
                existing_records = await self.client.retrieve(
                    collection_name=self.collection_name,
                    ids=[_chunk_point_id(c) for c in batch],
                    with_payload=False,
                    with_vectors=False,
                )
                existing_ids = {str(rec.id) for rec in existing_records}
                batch = [c for c in batch if _chunk_point_id(c) not in existing_ids]
                if not batch:
                    logger.info(
                        "Lot %d-%d déjà présent dans Qdrant (ignoré).",
                        start,
                        min(start + batch_size, len(chunks)),
                    )
                    continue

            texts = [chunk.text for chunk in batch]
            dense_vectors = await self.inference_client.embed_texts(texts)
            sparse_vectors = self._compute_sparse_vectors(texts)

            points: list[models.PointStruct] = []
            for chunk, dense_vec, sparse_vec in zip(
                batch, dense_vectors, sparse_vectors, strict=True
            ):
                points.append(
                    models.PointStruct(
                        id=_chunk_point_id(chunk),
                        vector={
                            DENSE_VECTOR_NAME: dense_vec,
                            SPARSE_VECTOR_NAME: sparse_vec,
                        },
                        payload=chunk.model_dump(),
                    )
                )

            await self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )
            total_upserted += len(points)
            logger.info(
                "Indexation Qdrant : +%d chunks insérés (%d / %d).",
                len(points),
                min(start + batch_size, len(chunks)),
                len(chunks),
            )

            if delay_seconds > 0 and (start + batch_size) < len(chunks):
                await asyncio.sleep(delay_seconds)

        return total_upserted

    @staticmethod
    def _build_doc_filter(doc_filter: str | None) -> models.Filter | None:
        if not doc_filter:
            return None
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="doc_name",
                    match=models.MatchValue(value=doc_filter),
                )
            ]
        )

    async def search_dense(
        self,
        query: str,
        limit: int = 10,
        doc_filter: str | None = None,
    ) -> list[models.ScoredPoint]:
        """Recherche sémantique pure (Baseline Evals)."""
        query_vector = (await self.inference_client.embed_texts([query]))[0]
        response = await self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            using=DENSE_VECTOR_NAME,
            query_filter=self._build_doc_filter(doc_filter),
            limit=limit,
            with_payload=True,
        )
        return response.points

    async def search_sparse(
        self,
        query: str,
        limit: int = 10,
        doc_filter: str | None = None,
    ) -> list[models.ScoredPoint]:
        """Recherche lexicale pure BM25."""
        sparse_vector = self._compute_sparse_vectors([query])[0]
        response = await self.client.query_points(
            collection_name=self.collection_name,
            query=sparse_vector,
            using=SPARSE_VECTOR_NAME,
            query_filter=self._build_doc_filter(doc_filter),
            limit=limit,
            with_payload=True,
        )
        return response.points

    async def search_hybrid_rrf(
        self,
        query: str,
        limit: int = 20,
        prefetch_limit: int = 20,
        doc_filter: str | None = None,
    ) -> list[models.ScoredPoint]:
        """Recherche hybride Dense + Sparse BM25 fusionnée par RRF côté Qdrant."""
        query_vector = (await self.inference_client.embed_texts([query]))[0]
        sparse_vector = self._compute_sparse_vectors([query])[0]
        q_filter = self._build_doc_filter(doc_filter)

        response = await self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=query_vector,
                    using=DENSE_VECTOR_NAME,
                    limit=prefetch_limit,
                    filter=q_filter,
                ),
                models.Prefetch(
                    query=sparse_vector,
                    using=SPARSE_VECTOR_NAME,
                    limit=prefetch_limit,
                    filter=q_filter,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return response.points

    async def count_points(self) -> int:
        res = await self.client.count(collection_name=self.collection_name, exact=True)
        return int(res.count)

    async def close(self) -> None:
        await self.client.close()
