import argparse
import json
import sys
from pathlib import Path

from evals.schema import GoldenDataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Valide le Golden Dataset du Projet 03.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evals/golden_dataset.json"),
        help="Chemin vers golden_dataset.json",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Dossier contenant les PDF sources",
    )
    parser.add_argument(
        "--draft",
        action="store_true",
        help="Désactive la vérification stricte des 100 questions pendant la rédaction",
    )
    args = parser.parse_args()

    if not args.dataset.exists():
        print(f"[ERREUR] Fichier introuvable : {args.dataset}", file=sys.stderr)
        sys.exit(1)

    raw_data = json.loads(args.dataset.read_text(encoding="utf-8"))
    dataset = GoldenDataset.model_validate(raw_data)

    counts = dataset.validate_distribution(strict_100=not args.draft)
    dataset.validate_against_pdfs(args.raw_dir)

    mode = "BROUILLON" if args.draft else "STRICT (100/100)"
    print(f"[OK] Dataset valide ({mode}) — Total : {len(dataset.items)} questions")
    print(f"     Répartition : {counts}")


if __name__ == "__main__":
    main()
