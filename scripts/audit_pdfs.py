from pathlib import Path

from pypdf import PdfReader


def audit_directory(pdf_dir: Path) -> None:
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"Aucun PDF trouvé dans {pdf_dir}")
        return

    total_pages = 0
    print(f"{'FICHIER':<45} | {'TAILLE':>8} | {'PAGES':>6} | {'SANS TEXTE':>10}")
    print("-" * 80)

    for pdf_path in pdf_files:
        reader = PdfReader(str(pdf_path))
        num_pages = len(reader.pages)
        total_pages += num_pages
        size_mb = pdf_path.stat().st_size / (1024 * 1024)

        # Échantillonnage rapide sur 1 page sur 5 pour détecter les PDF scannés
        sampled = reader.pages[::5]
        empty_pages = sum(1 for p in sampled if len((p.extract_text() or "").strip()) < 30)
        scan_ratio = f"{empty_pages}/{len(sampled)}"

        print(f"{pdf_path.name[:45]:<45} | {size_mb:>6.1f}Mo | {num_pages:>6} | {scan_ratio:>10}")

    print("-" * 80)
    print(f"TOTAL CORPUS : {len(pdf_files)} fichiers | {total_pages} pages")


if __name__ == "__main__":
    audit_directory(Path("data/raw"))
