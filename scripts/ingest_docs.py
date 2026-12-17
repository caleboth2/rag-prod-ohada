import argparse
import logging
import time
from pathlib import Path

from src.ingestion.models import DocumentChunk
from src.ingestion.parser import (
    build_chunks_from_blocks,
    build_docling_converter,
    extract_blocks_from_pdf,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def run_ingestion(raw_dir: Path, output_file: Path, batch_size: int = 40) -> None:
    pdf_files = sorted(raw_dir.glob("*.pdf"))
    if not pdf_files:
        logger.error("Aucun fichier PDF trouvé dans %s", raw_dir)
        return

    output_file.parent.mkdir(parents=True, exist_ok=True)
    converter = build_docling_converter(num_threads=4)
    total_chunks = 0
    start_global = time.perf_counter()

    # Écriture incrémentale : chaque document validé est immédiatement persisté
    with output_file.open("w", encoding="utf-8") as f_out:
        for pdf_path in pdf_files:
            t0 = time.perf_counter()
            blocks = extract_blocks_from_pdf(
                pdf_path=pdf_path,
                batch_size=batch_size,
                converter=converter,
            )
            doc_chunks: list[DocumentChunk] = build_chunks_from_blocks(
                doc_name=pdf_path.name,
                blocks=blocks,
            )

            for chunk in doc_chunks:
                f_out.write(chunk.model_dump_json() + "\n")
            f_out.flush()

            elapsed = time.perf_counter() - t0
            total_chunks += len(doc_chunks)
            avg_len = (
                sum(len(c.raw_text) for c in doc_chunks) // len(doc_chunks)
                if doc_chunks
                else 0
            )
            logger.info(
                "[OK] %s -> %d chunks générés (taille moy. %d car.) en %.1fs",
                pdf_path.name,
                len(doc_chunks),
                avg_len,
                elapsed,
            )

    total_elapsed = time.perf_counter() - start_global
    logger.info(
        "INGESTION TERMINÉE : %d chunks au total sauvegardés dans %s (%.1fs)",
        total_chunks,
        output_file,
        total_elapsed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingestion structurelle OHADA via Docling")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/chunks.jsonl"))
    parser.add_argument("--batch-size", type=int, default=40)
    args = parser.parse_args()

    run_ingestion(raw_dir=args.raw_dir, output_file=args.output, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
