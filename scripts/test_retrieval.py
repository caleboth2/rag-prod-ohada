import argparse
import asyncio
import logging

from src.core.config import get_settings
from src.core.inference import IndustrialInferenceClient
from src.retrieval.retriever import HybridRerankRetriever, RetrievalMode
from src.retrieval.vector_store import OhadaVectorStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


async def run_probe(query: str, mode: RetrievalMode, top_n: int) -> None:
    settings = get_settings()
    async with IndustrialInferenceClient(settings) as inference_client:
        store = OhadaVectorStore(settings, inference_client)
        try:
            retriever = HybridRerankRetriever(
                vector_store=store,
                inference_client=inference_client,
                settings=settings,
            )
            result = await retriever.retrieve(query=query, mode=mode, top_n=top_n)

            print(f"\n=== REQUÊTE : '{result.query}' ===")
            print(
                f"Mode : {result.mode.value} | Latence : {result.latency_ms} ms | "
                f"Retenus : {len(result.chunks)} | Rejetés (< seuil) : {result.filtered_out_count}"
            )
            print("-" * 85)

            if not result.chunks:
                print("Aucun chunk pertinent au-dessus du seuil de confiance.")
                return

            for rank, chunk in enumerate(result.chunks, start=1):
                score_str = (
                    f"rerank={chunk.rerank_score:.4f} (rrf={chunk.retrieval_score:.4f})"
                    if chunk.rerank_score is not None
                    else f"score={chunk.retrieval_score:.4f}"
                )
                ref = chunk.article_ref or "Sans article"
                print(
                    f"#{rank} [{chunk.doc_name} | Page {chunk.page_number} | {ref}] -> {score_str}"
                )
                print(f"    Extrait : {chunk.raw_text[:140]}...")
        finally:
            await store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Test comparatif Retrieval Hybride + Reranking")
    parser.add_argument(
        "--query",
        type=str,
        default="Délai de mise en demeure avant action sociale des associés",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=[m.value for m in RetrievalMode],
        default=RetrievalMode.HYBRID_RERANK.value,
    )
    parser.add_argument("--top-n", type=int, default=5)
    args = parser.parse_args()

    asyncio.run(run_probe(query=args.query, mode=RetrievalMode(args.mode), top_n=args.top_n))


if __name__ == "__main__":
    main()
