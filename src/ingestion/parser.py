from __future__ import annotations

import gc
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

from pypdf import PdfReader

from src.ingestion.models import DocumentChunk, ParsedBlock

if TYPE_CHECKING:
    from docling.document_converter import DocumentConverter

logger = logging.getLogger(__name__)

ARTICLE_PATTERN = re.compile(r"^(Article\s+\d+(?:-\d+)?)\b", re.IGNORECASE)


def build_docling_converter(num_threads: int = 4) -> DocumentConverter:
    """
    Configure Docling pour un traitement CPU frugal et déterministe :
    - OCR désactivé (corpus numérique natif validé)
    - Reconnaissance de structure des tableaux activée (crucial pour SYSCOHADA)
    """
    try:
        from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption
    except ImportError as exc:
        raise ImportError(
            "Le module 'docling' est requis pour le parsing PDF. "
            "Installe l'extra d'ingestion avec : uv sync --extra ingest"
        ) from exc

    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = False
    pipeline_options.do_table_structure = True
    pipeline_options.generate_page_images = False
    pipeline_options.generate_picture_images = False
    pipeline_options.accelerator_options = AcceleratorOptions(
        num_threads=num_threads,
        device=AcceleratorDevice.CPU,
    )

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        }
    )


def extract_blocks_from_pdf(
    pdf_path: Path,
    batch_size: int = 40,
    converter: DocumentConverter | None = None,
) -> list[ParsedBlock]:
    """
    Extrait les blocs structurés d'un PDF par tranches de `batch_size` pages
    afin de maintenir une empreinte mémoire faible (< 1.5 Go RAM).
    """
    try:
        from docling_core.types.doc import DocItemLabel, TableItem
    except ImportError as exc:
        raise ImportError(
            "Le module 'docling-core' est requis pour l'extraction PDF. "
            "Installe l'extra d'ingestion avec : uv sync --extra ingest"
        ) from exc

    ignored_labels = {DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER}
    heading_labels = {DocItemLabel.TITLE, DocItemLabel.SECTION_HEADER}

    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)
    del reader

    active_converter = converter or build_docling_converter()
    blocks: list[ParsedBlock] = []

    for start_page in range(1, total_pages + 1, batch_size):
        end_page = min(start_page + batch_size - 1, total_pages)
        logger.info(
            "Parsing %s : pages %d à %d / %d",
            pdf_path.name,
            start_page,
            end_page,
            total_pages,
        )

        result = active_converter.convert(
            str(pdf_path),
            page_range=(start_page, end_page),
        )
        doc = result.document

        for item, _level in doc.iterate_items():
            label = getattr(item, "label", None)
            if label in ignored_labels:
                continue

            prov_list = getattr(item, "prov", None) or []
            if not prov_list:
                continue
            page_no = int(prov_list[0].page_no)

            if isinstance(item, TableItem):
                table_md = item.export_to_markdown(doc=doc).strip()
                if len(table_md) >= 15:
                    blocks.append(
                        ParsedBlock(
                            text=table_md,
                            page_number=page_no,
                            is_heading=False,
                            is_table=True,
                        )
                    )
                continue

            raw_text = (getattr(item, "text", None) or "").strip()
            if not raw_text:
                continue

            is_heading = label in heading_labels
            blocks.append(
                ParsedBlock(
                    text=raw_text,
                    page_number=page_no,
                    is_heading=is_heading,
                    is_table=False,
                )
            )

        # Libération explicite de la mémoire entre deux tranches
        del result
        del doc
        gc.collect()

    return blocks


def _split_long_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Découpe un article exceptionnellement long en respectant les frontières de phrases."""
    if len(text) <= max_chars:
        return [text]

    parts: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + max_chars, text_len)
        if end < text_len:
            # Cherche la fin de phrase ou l'espace le plus proche avant la limite
            split_pos = text.rfind(". ", start + max_chars // 2, end)
            if split_pos == -1:
                split_pos = text.rfind(" ", start + max_chars // 2, end)
            if split_pos != -1:
                end = split_pos + 1

        segment = text[start:end].strip()
        if segment:
            parts.append(segment)

        if end >= text_len:
            break
        start = max(end - overlap_chars, start + 1)

    return parts


def build_chunks_from_blocks(
    doc_name: str,
    blocks: list[ParsedBlock],
    max_chars: int = 1600,
    overlap_chars: int = 200,
) -> list[DocumentChunk]:
    """
    Regroupe les blocs extraits en chunks cohérents par section et article juridique :
    - Ne coupe jamais un article court en deux.
    - Conserve le numéro de page physique exact du début de l'unité.
    - Enrichit chaque chunk avec le titre de section courant et la référence d'article.
    """
    chunks: list[DocumentChunk] = []
    current_section = "Préambule / Dispositions générales"
    current_article: str | None = None
    buffer: list[str] = []
    buffer_page: int | None = None

    def flush_buffer() -> None:
        nonlocal buffer, buffer_page
        if not buffer or buffer_page is None:
            buffer = []
            return

        combined = "\n".join(buffer).strip()
        if len(combined) >= 25:
            sub_parts = _split_long_text(
                combined, max_chars=max_chars, overlap_chars=overlap_chars
            )
            for part in sub_parts:
                chunks.append(
                    DocumentChunk.create(
                        doc_name=doc_name,
                        page_number=buffer_page,
                        section_title=current_section,
                        article_ref=current_article,
                        raw_text=part,
                        chunk_index=len(chunks),
                    )
                )
        buffer = []
        buffer_page = None

    for block in blocks:
        clean_line = block.text.strip()
        if not clean_line:
            continue

        # 1. Détection d'un titre de chapitre / section
        if block.is_heading and not ARTICLE_PATTERN.match(clean_line):
            flush_buffer()
            current_section = " ".join(clean_line.split())[:180]
            current_article = None
            continue

        # 2. Détection d'un nouvel article juridique (ex. "Article 167")
        article_match = ARTICLE_PATTERN.match(clean_line)
        if article_match:
            flush_buffer()
            current_article = article_match.group(1).title()
            buffer = [clean_line]
            buffer_page = block.page_number
            continue

        # 3. Ajout au tampon courant (ou flush si dépassement de taille ou changement de page)
        projected_len = sum(len(x) for x in buffer) + len(clean_line)
        if buffer and (projected_len > max_chars or block.is_table):
            flush_buffer()

        if buffer_page is None:
            buffer_page = block.page_number
        buffer.append(clean_line)

    flush_buffer()
    return chunks
