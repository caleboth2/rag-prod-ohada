import argparse
import asyncio
import logging
import sys
from pathlib import Path

from src.core.config import get_settings
from src.core.inference import IndustrialInferenceClient
from src.ingestion.models import DocumentChunk
from src.retrieval.vector_store import OhadaVectorStore, _to_point_id

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_chunks(jsonl_path: Path) -> list[DocumentChunk]:
    """Charge et valide les chunks depuis le fichier JSONL produit par Docling."""
    if not jsonl_path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {jsonl_path}. Lance d'abord ingest_docs.py."
        )

    chunks: list[DocumentChunk] = []
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                chunks.append(DocumentChunk.model_validate_json(stripped))
            except Exception as exc:
                raise ValueError(f"Erreur de validation ligne {line_num} : {exc}") from exc
    return chunks


async def get_existing_point_ids(store: OhadaVectorStore) -> set[str]:
    """Récupère tous les IDs réellement présents dans Qdrant."""
    existing_ids: set[str] = set()
    offset = None

    while True:
        records, offset = await store.client.scroll(
            collection_name=store.collection_name,
            limit=256,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )

        existing_ids.update(str(record.id) for record in records)

        if offset is None:
            break

    return existing_ids


async def run_indexing(
    chunks_path: Path,
    batch_size: int = 20,
    recreate: bool = False,
) -> None:
    """Orchestre la création de la collection Qdrant et l'indexation hybride par lots."""
    settings = get_settings()
    chunks = load_chunks(chunks_path)
    total_chunks = len(chunks)
    logger.info("%d chunks chargés depuis %s", total_chunks, chunks_path)

    if not chunks:
        logger.warning("Aucun chunk à indexer.")
        return

    async with IndustrialInferenceClient(settings) as inference_client:
        store = OhadaVectorStore(settings=settings, inference_client=inference_client)

        if recreate and await store.client.collection_exists(settings.qdrant_collection):
            logger.info("Suppression de la collection existante : %s", settings.qdrant_collection)
            await store.client.delete_collection(settings.qdrant_collection)

        collection_exists = await store.client.collection_exists(settings.qdrant_collection)
        if not collection_exists:
            probe_vec = (await inference_client.embed_texts(["test dimension"]))[0]
            if len(probe_vec) != settings.embedding_dimensions:
                raise ValueError(
                    f"Incohérence de dimension : {settings.embedding_model} renvoie "
                    f"{len(probe_vec)}D au lieu de {settings.embedding_dimensions}D."
                )
            await store.ensure_collection(vector_size=len(probe_vec))

        existing_ids = await get_existing_point_ids(store)
        expected_ids = {_to_point_id(chunk.content_hash) for chunk in chunks}
        present_ids = expected_ids & existing_ids
        missing_chunks = [
            chunk
            for chunk in chunks
            if _to_point_id(chunk.content_hash) not in existing_ids
        ]

        logger.info(
            "Reprise par ID : %d chunks déjà présents, %d chunks manquants.",
            len(present_ids),
            len(missing_chunks),
        )

        if not missing_chunks:
            logger.info(
                "Collection '%s' déjà complète (%d points). Rien à indexer.",
                settings.qdrant_collection,
                len(present_ids),
            )
            return

        await store.upsert_chunks(missing_chunks, batch_size=batch_size)

        final_count = (
            await store.client.count(collection_name=settings.qdrant_collection, exact=True)
        ).count
        logger.info(
            "Indexation terminée : %d / %d points vérifiés dans '%s'.",
            final_count,
            total_chunks,
            settings.qdrant_collection,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Indexation hybride (Dense + BM25) des chunks OHADA dans Qdrant"
    )
    parser.add_argument(
        "--chunks-file",
        type=Path,
        default=Path("data/processed/chunks.jsonl"),
        help="Chemin vers le fichier JSONL produit par Docling",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Taille des lots d'embeddings et d'insertion Qdrant",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Supprime et recrée la collection Qdrant avant indexation",
    )
    args = parser.parse_args()

    try:
        asyncio.run(
            run_indexing(
                chunks_path=args.chunks_file,
                batch_size=args.batch_size,
                recreate=args.recreate,
            )
        )
    except Exception as exc:
        logger.error("Échec de l'indexation Qdrant : %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
