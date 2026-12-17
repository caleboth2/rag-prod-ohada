from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field, model_validator
from pypdf import PdfReader


def _normalize_text(text: str) -> str:
    """Normalise les espaces et sauts de ligne pour comparer un extrait PDF."""
    return " ".join(text.split()).lower()


class QuestionCategory(str, Enum):
    FACTUAL = "factual"            # 70 questions : réponse directe dans 1 section/page
    MULTI_HOP = "multi_hop"        # 15 questions : croisement de 2+ articles/pages
    OUT_OF_SCOPE = "out_of_scope"  # 15 questions : hors corpus (refus obligatoire)


class ExpectedCitation(BaseModel):
    doc_name: str = Field(..., min_length=3, description="Nom exact du PDF dans data/raw/")
    page_number: int = Field(..., ge=1, description="Numéro de page physique 1-indexed du PDF")
    evidence_quote: str = Field(
        ...,
        min_length=10,
        description="Extrait exact présent sur cette page prouvant la réponse",
    )


class GoldenQuestion(BaseModel):
    id: str = Field(..., pattern=r"^Q-\d{3}$", description="Identifiant unique format Q-001")
    category: QuestionCategory
    question: str = Field(..., min_length=10)
    is_answerable: bool
    expected_answer: str = Field(..., min_length=5)
    expected_citations: list[ExpectedCitation] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_category_rules(self) -> "GoldenQuestion":
        if self.category == QuestionCategory.OUT_OF_SCOPE:
            if self.is_answerable:
                raise ValueError(f"{self.id}: out_of_scope doit avoir is_answerable=False.")
            if len(self.expected_citations) != 0:
                raise ValueError(f"{self.id}: out_of_scope ne doit avoir aucune citation.")
        else:
            if not self.is_answerable:
                raise ValueError(f"{self.id}: {self.category.value} doit avoir is_answerable=True.")
            if len(self.expected_citations) == 0:
                raise ValueError(f"{self.id}: au moins une citation attendue est requise.")

        if self.category == QuestionCategory.MULTI_HOP and len(self.expected_citations) < 2:
            raise ValueError(
                f"{self.id}: une question multi_hop doit référencer au moins 2 citations."
            )
        return self


class GoldenDataset(BaseModel):
    version: str = Field(..., min_length=1)
    corpus_description: str = Field(..., min_length=10)
    items: list[GoldenQuestion]

    def validate_distribution(self, strict_100: bool = True) -> dict[str, int]:
        """Vérifie l'unicité des IDs et les quotas cibles (70 / 15 / 15)."""
        ids = [item.id for item in self.items]
        if len(ids) != len(set(ids)):
            raise ValueError("Des identifiants de questions sont dupliqués dans le dataset.")

        counts = {
            QuestionCategory.FACTUAL.value: sum(
                1 for i in self.items if i.category == QuestionCategory.FACTUAL
            ),
            QuestionCategory.MULTI_HOP.value: sum(
                1 for i in self.items if i.category == QuestionCategory.MULTI_HOP
            ),
            QuestionCategory.OUT_OF_SCOPE.value: sum(
                1 for i in self.items if i.category == QuestionCategory.OUT_OF_SCOPE
            ),
        }

        if strict_100:
            if len(self.items) != 100:
                raise ValueError(
                    f"Le dataset doit contenir 100 questions (actuel : {len(self.items)})."
                )
            expected_quotas = {"factual": 70, "multi_hop": 15, "out_of_scope": 15}
            if counts != expected_quotas:
                raise ValueError(f"Répartition invalide : {counts} (attendu : {expected_quotas}).")

        return counts

    def validate_against_pdfs(self, raw_data_dir: Path) -> None:
        """Vérifie que chaque PDF, page physique et extrait existe dans data/raw/."""
        readers_cache: dict[str, PdfReader] = {}

        for item in self.items:
            for citation in item.expected_citations:
                pdf_path = raw_data_dir / citation.doc_name
                if not pdf_path.exists():
                    raise FileNotFoundError(
                        f"{item.id}: fichier introuvable dans {raw_data_dir} -> {citation.doc_name}"
                    )

                if citation.doc_name not in readers_cache:
                    readers_cache[citation.doc_name] = PdfReader(str(pdf_path))

                reader = readers_cache[citation.doc_name]
                max_pages = len(reader.pages)
                if citation.page_number > max_pages:
                    raise ValueError(
                        f"{item.id}: page {citation.page_number} hors limites pour "
                        f"{citation.doc_name} (total : {max_pages} pages)."
                    )

                page_text = reader.pages[citation.page_number - 1].extract_text() or ""
                if _normalize_text(citation.evidence_quote) not in _normalize_text(page_text):
                    raise ValueError(
                        f"{item.id}: extrait introuvable sur la page {citation.page_number} "
                        f"de {citation.doc_name} -> '{citation.evidence_quote[:60]}...'"
                    )
