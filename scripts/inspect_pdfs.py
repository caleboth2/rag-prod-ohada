import argparse
import sys
from pathlib import Path

from pypdf import PdfReader


def search_keyword(raw_dir: Path, keyword: str, max_hits: int = 15) -> None:
    """Recherche un mot-clé dans tous les PDF et affiche le numéro de page physique."""
    query = keyword.lower()
    hits = 0

    for pdf_path in sorted(raw_dir.glob("*.pdf")):
        reader = PdfReader(str(pdf_path))
        for idx, page in enumerate(reader.pages, start=1):
            text = " ".join((page.extract_text() or "").split())
            pos = text.lower().find(query)
            if pos != -1:
                start = max(0, pos - 60)
                end = min(len(text), pos + len(keyword) + 100)
                snippet = text[start:end]
                print(f"[{pdf_path.name} | Page {idx}] ...{snippet}...")
                hits += 1
                if hits >= max_hits:
                    print(f"\nLimite de {max_hits} résultats atteinte.")
                    return

    if hits == 0:
        print(f"Aucune occurrence trouvée pour '{keyword}' dans {raw_dir}.")


def dump_page(pdf_path: Path, page_number: int) -> None:
    """Affiche le texte brut d'une page physique précise (1-indexed)."""
    if not pdf_path.exists():
        print(f"Fichier introuvable : {pdf_path}", file=sys.stderr)
        sys.exit(1)

    reader = PdfReader(str(pdf_path))
    if page_number < 1 or page_number > len(reader.pages):
        print(f"Page invalide (1 à {len(reader.pages)}).", file=sys.stderr)
        sys.exit(1)

    text = reader.pages[page_number - 1].extract_text() or ""
    print(f"=== {pdf_path.name} — PAGE PHYSIQUE {page_number}/{len(reader.pages)} ===")
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspecteur de pages PDF OHADA")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--search", type=str, help="Mot-clé ou article à localiser")
    parser.add_argument("--file", type=str, help="Nom du PDF dans data/raw/")
    parser.add_argument("--page", type=int, help="Numéro de page physique (1-indexed)")
    args = parser.parse_args()

    if args.search:
        search_keyword(args.raw_dir, args.search)
    elif args.file and args.page:
        dump_page(args.raw_dir / args.file, args.page)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
