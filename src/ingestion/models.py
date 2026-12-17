import hashlib
import uuid

from pydantic import BaseModel, Field


class ParsedBlock(BaseModel):
    """Unité élémentaire extraite d'une page PDF avant regroupement en chunks."""

    text: str = Field(..., min_length=1)
    page_number: int = Field(..., ge=1)
    is_heading: bool = False
    is_table: bool = False


class DocumentChunk(BaseModel):
    """Fragment documentaire structuré et prêt pour l'indexation hybride Qdrant."""

    chunk_id: str = Field(..., description="UUIDv5 déterministe compatible Qdrant")
    content_hash: str = Field(..., description="Empreinte SHA-256 du texte brut normalisé")
    doc_name: str = Field(..., min_length=3)
    page_number: int = Field(..., ge=1)
    section_title: str = Field(default="Préambule / Dispositions générales")
    article_ref: str | None = Field(default=None)
    raw_text: str = Field(..., min_length=10, description="Texte exact extrait du PDF")
    text: str = Field(..., min_length=10, description="Texte enrichi avec fil d'Ariane")

    @classmethod
    def create(
        cls,
        doc_name: str,
        page_number: int,
        section_title: str,
        article_ref: str | None,
        raw_text: str,
        chunk_index: int,
    ) -> "DocumentChunk":
        normalized = " ".join(raw_text.split())
        content_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()

        # UUIDv5 déterministe : garantit l'idempotence des upserts dans Qdrant
        seed = f"{doc_name}:{page_number}:{chunk_index}:{content_hash}"
        chunk_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, seed))

        header_parts = [doc_name, section_title]
        if article_ref:
            header_parts.append(article_ref)
        contextual_prefix = f"[{' | '.join(header_parts)}]\n"

        return cls(
            chunk_id=chunk_id,
            content_hash=content_hash,
            doc_name=doc_name,
            page_number=page_number,
            section_title=section_title,
            article_ref=article_ref,
            raw_text=normalized,
            text=f"{contextual_prefix}{normalized}",
        )
