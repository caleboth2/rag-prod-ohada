from src.ingestion.models import ParsedBlock
from src.ingestion.parser import build_chunks_from_blocks


def test_chunker_preserves_legal_article_boundaries_and_pages():
    blocks = [
        ParsedBlock(text="Titre 2 - Action sociale", page_number=37, is_heading=True),
        ParsedBlock(
            text="Article 167 Un ou plusieurs associés peuvent intenter l'action sociale.",
            page_number=37,
        ),
        ParsedBlock(
            text="Article 168 Les statuts ne peuvent subordonner l'exercice de l'action sociale.",
            page_number=38,
        ),
    ]

    chunks = build_chunks_from_blocks(doc_name="AUSCGIE-2014_fr.pdf", blocks=blocks)

    assert len(chunks) == 2
    assert chunks[0].page_number == 37
    assert chunks[0].article_ref == "Article 167"
    assert chunks[0].section_title == "Titre 2 - Action sociale"
    assert "[AUSCGIE-2014_fr.pdf | Titre 2 - Action sociale | Article 167]" in chunks[0].text

    assert chunks[1].page_number == 38
    assert chunks[1].article_ref == "Article 168"


def test_chunk_id_is_deterministic_for_qdrant_idempotency():
    blocks = [
        ParsedBlock(text="Chapitre 1 - Dispositions générales", page_number=5, is_heading=True),
        ParsedBlock(
            text=(
                "Article 1 Toute société commerciale est soumise "
                "aux dispositions du présent Acte."
            ),
            page_number=5,
        ),
    ]

    run_1 = build_chunks_from_blocks(doc_name="AUSCGIE-2014_fr.pdf", blocks=blocks)
    run_2 = build_chunks_from_blocks(doc_name="AUSCGIE-2014_fr.pdf", blocks=blocks)

    assert run_1[0].chunk_id == run_2[0].chunk_id
    assert run_1[0].content_hash == run_2[0].content_hash


def test_long_article_splits_with_overlap_without_losing_metadata():
    long_body = "Article 200 " + ("La société doit tenir une comptabilité régulière. " * 60)
    blocks = [
        ParsedBlock(text="Titre 3 - Comptes sociaux", page_number=62, is_heading=True),
        ParsedBlock(text=long_body, page_number=62),
    ]

    chunks = build_chunks_from_blocks(
        doc_name="AUSCGIE-2014_fr.pdf",
        blocks=blocks,
        max_chars=800,
        overlap_chars=100,
    )

    assert len(chunks) >= 3
    for chunk in chunks:
        assert chunk.page_number == 62
        assert chunk.article_ref == "Article 200"
        assert len(chunk.raw_text) <= 800
