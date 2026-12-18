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

_ORDINAL = (
    r"(?:PR[ÉE]LIMINAIRE|UNIQUE|PREMI[ÈE]RE?|DEUXI[ÈE]ME|TROISI[ÈE]ME|"
    r"QUATRI[ÈE]ME|CINQUI[ÈE]ME|SIXI[ÈE]ME|\d+(?:er|e|ème)?|"
    r"(?-i:X{1,3}(?:IX|IV|V?I{0,3})?|IX|IV|V?I{1,3}|V))"
)

_HEADING_LEVEL_PATTERNS: list[tuple[int, re.Pattern[str]]] = [
    (
        0,
        re.compile(
            rf"^(?:PARTIE\s+{_ORDINAL}|"
            r"(?:PREMI[ÈE]RE|DEUXI[ÈE]ME|TROISI[ÈE]ME|QUATRI[ÈE]ME)\s+PARTIE)\b",
            re.IGNORECASE,
        ),
    ),
    (1, re.compile(rf"^LIVRE\s+{_ORDINAL}\b", re.IGNORECASE)),
    (2, re.compile(rf"^TITRE\s+{_ORDINAL}\b", re.IGNORECASE)),
    (3, re.compile(rf"^SOUS-TITRE\s+{_ORDINAL}\b", re.IGNORECASE)),
    (4, re.compile(rf"^CHAPITRE\s+{_ORDINAL}\b", re.IGNORECASE)),
    (5, re.compile(rf"^SECTION\s+{_ORDINAL}\b", re.IGNORECASE)),
    (6, re.compile(rf"^SOUS-SECTION\s+{_ORDINAL}\b", re.IGNORECASE)),
    (7, re.compile(rf"^(?:PARAGRAPHE|§)\s*{_ORDINAL}\b", re.IGNORECASE)),
]


class _LegalBreadcrumbTracker:
    """Maintient le fil d'Ariane hiérarchique (Partie › Livre › ... › Section)."""

    def __init__(
        self,
        default: str = "Préambule / Dispositions générales",
        max_level_chars: int = 90,
        max_total_chars: int = 320,
    ) -> None:
        self._default = default
        self._max_level_chars = max_level_chars
        self._max_total_chars = max_total_chars
        self._levels: dict[int, str] = {}
        self._pending_bare_level: int | None = None

    @staticmethod
    def match_structural_level(line: str) -> tuple[int, bool] | None:
        """Retourne (niveau, is_bare) si la ligne est un titre juridique OHADA."""
        for level, pattern in _HEADING_LEVEL_PATTERNS:
            match = pattern.match(line)
            if match:
                remainder = line[match.end() :].strip(" \t:-–—.")
                return level, len(remainder) == 0
        return None

    def _clean(self, text: str) -> str:
        return " ".join(text.split())[: self._max_level_chars]

    def update_structural(self, level: int, line: str, is_bare: bool) -> None:
        for existing in list(self._levels):
            if existing >= level:
                del self._levels[existing]
        self._levels[level] = self._clean(line)
        self._pending_bare_level = level if is_bare else None

    def can_attach_subtitle(self, line: str, is_heading: bool, is_table: bool) -> bool:
        if self._pending_bare_level is None or is_table:
            return False
        if is_heading:
            return True
        return len(line) <= 120 and not line.endswith((".", ";"))

    def attach_subtitle(self, line: str) -> None:
        if self._pending_bare_level is None:
            return
        lvl = self._pending_bare_level
        prefix = self._levels.get(lvl, "").rstrip(" :-–—")
        subtitle = " ".join(line.split())
        combined = f"{prefix} - {subtitle}" if prefix else subtitle
        self._levels[lvl] = combined[: self._max_level_chars]
        self._pending_bare_level = None

    def update_generic(self, line: str) -> None:
        self._pending_bare_level = None
        self._levels[8] = self._clean(line)

    def clear_pending(self) -> None:
        self._pending_bare_level = None

    def format_breadcrumb(self) -> str:
        if not self._levels:
            return self._default
        parts = [self._levels[lvl] for lvl in sorted(self._levels)]
        while len(parts) > 2 and len(" › ".join(parts)) > self._max_total_chars:
            parts.pop(0)
        return " › ".join(parts)[: self._max_total_chars]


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
    - Enrichit chaque chunk avec le fil d'Ariane hiérarchique et la référence d'article.
    """
    chunks: list[DocumentChunk] = []
    tracker = _LegalBreadcrumbTracker()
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
            breadcrumb = tracker.format_breadcrumb()
            for part in sub_parts:
                chunks.append(
                    DocumentChunk.create(
                        doc_name=doc_name,
                        page_number=buffer_page,
                        section_title=breadcrumb,
                        article_ref=current_article,
                        raw_text=part,
                        chunk_index=len(chunks),
                    )
                )
        buffer = []
        buffer_page = None

    for block in blocks:
        clean_line = " ".join(block.text.split())
        if not clean_line:
            continue

        # 1. Détection d'un nouvel article juridique (ex. "Article 387")
        article_match = ARTICLE_PATTERN.match(clean_line)
        if article_match:
            flush_buffer()
            tracker.clear_pending()
            current_article = article_match.group(1).title()
            buffer = [block.text.strip()]
            buffer_page = block.page_number
            continue

        # 2. Détection d'un titre juridique structurant (Partie/Livre/Titre/Chapitre/Section)
        structural = _LegalBreadcrumbTracker.match_structural_level(clean_line)
        is_structural_heading = structural is not None and (
            block.is_heading
            or (
                not block.is_table
                and len(clean_line) <= 140
                and not clean_line.endswith((".", ";"))
            )
        )
        if is_structural_heading and structural is not None:
            flush_buffer()
            level, is_bare = structural
            tracker.update_structural(level, clean_line, is_bare=is_bare)
            current_article = None
            continue

        # 3. Rattachement d'un sous-titre sur ligne suivante (ex. "LIVRE 4" puis "SOCIÉTÉ ANONYME")
        if tracker.can_attach_subtitle(
            clean_line, is_heading=block.is_heading, is_table=block.is_table
        ):
            flush_buffer()
            tracker.attach_subtitle(clean_line)
            current_article = None
            continue

        # 4. Autre titre non structurant (ne détruit pas les parents Partie/Livre/Titre)
        if block.is_heading:
            flush_buffer()
            tracker.update_generic(clean_line)
            current_article = None
            continue

        # 5. Contenu métier : ajout au tampon courant
        tracker.clear_pending()
        raw_block_text = block.text.strip()
        projected_len = sum(len(x) for x in buffer) + len(raw_block_text)
        if buffer and (projected_len > max_chars or block.is_table):
            flush_buffer()

        if buffer_page is None:
            buffer_page = block.page_number
        buffer.append(raw_block_text)

    flush_buffer()
    return chunks
