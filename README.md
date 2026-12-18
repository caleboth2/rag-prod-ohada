# rag-prod-ohada

![CI](https://github.com/caleboth2/rag-prod-ohada/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Moteur **RAG hybride** conçu pour la documentation juridique et comptable **OHADA** (Dense + BM25 + RRF + Cross-Encoder), avec sorties JSON structurées et **pare-feu déterministe des citations** (`verify_and_sanitize_output`).

---

## Architecture

1. **Ingestion structurelle (`src/ingestion/`)** — Parsing PDF par tranches via **Docling** (OCR désactivé, détection des tableaux activée pour le SYSCOHADA, import paresseux dans `parser.py` pour garder la CI et l'image API légères). Découpage respectant les titres de sections et frontières d'articles (`Article X`).
2. **Stockage hybride (`src/retrieval/vector_store.py`)** — **Qdrant** stockant à la fois des vecteurs denses (`/v1/embeddings`) et des vecteurs creux **BM25** (`Qdrant/bm25` via `fastembed`), avec filtrage sur `doc_name`.
3. **Retrieval Two-Stage (`src/retrieval/retriever.py`)** — Trois modes sélectionnables : `dense`, `hybrid` (fusion **RRF** côté Qdrant) et `hybrid_rerank` (rappel hybride Top 20 puis **Cross-Encoder** `/rerank` Top 5 avec seuil de rejet `rerank_score_threshold`).
4. **Inférence agnostique (`src/core/inference.py`)** — Client unifié compatible :
   - **LLM** (`/v1/chat/completions`, `response_format` JSON Schema strict) : vLLM v0.12+, SGLang, OpenAI, Groq, OpenRouter.
   - **Embeddings** (`/v1/embeddings`) : HF TEI, vLLM, Gemini (OpenAI-compatible), OpenAI.
   - **Reranker** (`RERANKER_PROVIDER=auto|tei|standard|local`) : HF TEI (`texts` + `truncate`), vLLM/Jina/Cohere (`documents` + `top_n`), ou Cross-Encoder local ONNX via FastEmbed.
5. **Génération & garde-fou déterministe (`src/generation/generator.py`)** — Vérification programmatique de chaque `chunk_id` et de chaque extrait littéral (`quote`) contre le `raw_text` injecté. Les métadonnées (`doc_name`, `page_number`, `article_ref`) proviennent exclusivement de Qdrant ; à défaut de citation valide, bascule *fail-safe* vers `insufficient_context`.
6. **API (`src/api/main.py`)** — FastAPI asynchrone exposant `GET /health` et `POST /api/v1/query` avec logs JSON structurés (statut, citations validées/rejetées, latences retrieval/génération).

---

## Structure du dépôt

```text
.
├── .github/workflows/ci.yml   # Ruff, Pytest (sans Docling), Compose config & Docker build
├── Dockerfile                 # Multi-stage durci (Python 3.13, uv 0.13.13, non-root UID 10001)
├── docker-compose.yml         # Stack Qdrant + API, profil optionnel --profile on-prem-gpu
├── .env.example               # Gabarit de variables (aucun secret)
├── .python-version            # 3.13
├── pyproject.toml / uv.lock   # Dépendances verrouillées (extra optionnel : ingest)
├── src/                       # core, ingestion, retrieval, generation, api
├── scripts/                   # audit_pdfs, inspect_pdfs, ingest_docs, index_qdrant, test_retrieval
├── evals/                     # golden_dataset.json, métriques, runner avec checkpoint et rapport
└── tests/                     # 18 tests unitaires et d'intégration mockés (respx / Qdrant in-memory)
```

> **Note données :** Aucun PDF OHADA n'est versionné dans Git (`data/raw/`, `data/processed/` et `data/archive/` sont ignorés). Placez vos propres copies officielles dans `data/raw/`.

---

## Démarrage rapide

### 1. Configuration

```bash
cp .env.example .env
# Renseigner les URLs, modèles et clés API (ne jamais commiter .env)
```

### 2. Déploiement Docker Compose

**Mode API externe (Qdrant + FastAPI) :**

```bash
docker compose up -d --build
curl [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
```

**Mode souverain GPU NVIDIA (`vLLM` + `HF TEI`) :**

```bash
# Dans .env, basculer vers les noms DNS Docker internes :
# LLM_BASE_URL=http://vllm:8000/v1
# EMBEDDING_BASE_URL=http://tei-embed:80/v1
# RERANKER_BASE_URL=http://tei-rerank:80/rerank
# RERANKER_PROVIDER=tei
docker compose --profile on-prem-gpu up -d --build
```

> **Contraintes matérielles (`on-prem-gpu`) :**
> - `Qwen/Qwen2.5-14B-Instruct` en BF16 (~28 Go pour les poids seuls, hors KV cache) exige ≥ 48 Go de VRAM. Sur un GPU 24 Go, surcharger `VLLM_MODEL` avec un modèle 7B ou quantifié (FP8/AWQ).
> - Adapter `TEI_IMAGE_TAG` à l'architecture GPU cible (ex. `86-1.10`, `89-1.10`, `hopper-1.10`, `cuda-1.10`, `cpu-1.10`).
> - L'image `vllm/vllm-openai:v0.35.0` embarque CUDA 13.2 : vérifier la compatibilité du pilote hôte (`nvidia-smi`).
> - Sur une migration depuis un volume Qdrant `v1.13.x`, recréer l'index proprement (Qdrant ne supporte pas le saut direct de plusieurs versions mineures sur un volume existant).

### 3. Développement local (avec `uv`)

```bash
# Installation standard (API, tests, evals — sans PyTorch/Docling)
uv sync --frozen

# Avec l'extra d'ingestion PDF (Docling)
uv sync --frozen --extra ingest

# Qualité et tests
uv run --no-sync ruff check .
uv run --no-sync pytest -v
```

### 4. Pipeline d'ingestion, d'indexation et de test

```bash
# 1. Auditer les PDF présents dans data/raw/
uv run --no-sync python -m scripts.audit_pdfs

# 2. Extraire et découper en chunks JSONL (nécessite --extra ingest)
uv run --no-sync python -m scripts.ingest_docs --raw-dir data/raw --output data/processed/chunks.jsonl --batch-size 40

# 3. Indexer dans Qdrant (Dense + Sparse BM25, reprise idempotente)
uv run --no-sync python -m scripts.index_qdrant --chunks-file data/processed/chunks.jsonl --batch-size 20

# 4. Sonder la recherche sans génération LLM
uv run --no-sync python -m scripts.test_retrieval --query "Délai de mise en demeure avant action sociale des associés" --mode hybrid_rerank --top-n 5
```

### 5. Appel de l'API

```bash
curl -X POST [http://127.0.0.1:8000/api/v1/query](http://127.0.0.1:8000/api/v1/query) \
  -H "Content-Type: application/json" \
  -d '{"question": "Quel est le délai de mise en demeure avant l'\''action sociale ?", "mode": "hybrid_rerank", "top_n": 5}'
```

Modes disponibles : `dense`, `hybrid`, `hybrid_rerank`. Paramètre optionnel : `doc_filter` (ex. `AUSCGIE-2014_fr.pdf`).

---

## Évaluation (`evals/`)

```bash
# Valider le dataset (mode brouillon tant que < 100 questions)
uv run --no-sync python -m evals.validate_dataset --draft

# Lancer le benchmark complet (ou ajouter --retrieval-only / --skip-judge)
uv run --no-sync python -m evals.run_evals
```

### Résultats de référence préliminaires (`2026-12-16 02:10 UTC`, pré-durcissement `[P3-09]`)

Mesurés sur `golden_dataset.json` `v1.0.0` (**24 questions** : 7 `factual`, 2 `multi_hop`, 15 `out_of_scope`) — **à rejouer** après les correctifs d'inférence vLLM / HF TEI :

| Mode | Hit@5 | Recall@5 | Multi-Hop Recall@5 | Refus hors corpus | Citations certifiées | Faithfulness | P50 global | P50 `answered` | P95 global |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | 100,0 % | 100,0 % | 100,0 % | 100,0 % | 100,0 % | 100,0 % (n=8) | 6 552 ms | 7 288 ms | 11 086 ms |
| `hybrid` | 100,0 % | 100,0 % | 100,0 % | 100,0 % | 100,0 % | 100,0 % (n=8) | 7 684 ms | 8 392 ms | 14 061 ms |
| `hybrid_rerank` | 88,9 % | 88,9 % | 100,0 % | 100,0 % | 100,0 % | 100,0 % (n=7) | 1 196 ms | 6 642 ms | 8 301 ms |

**Limites méthodologiques connues :**
- **Biais de latence global :** le P50 de `1 196 ms` en `hybrid_rerank` reflète le court-circuit de `17/24` questions refusées (~1,1 s sans appel LLM). Sur les 7 questions réellement répondues, le P50 est de `6 642 ms`.
- **Déséquilibre & couverture corpus :** 62,5 % des questions sont `out_of_scope`, et aucune citation attendue ne couvre encore `AUPSRVE-2023_fr.pdf` ni `SYCEBNL-2022_fr.pdf` (couverture limitée à `AUSCGIE-2014_fr.pdf` et `AUDCIF-2017_fr.pdf`).
- **Échecs ouverts identifiés :** `Q-001` (capital minimum SA, perdu uniquement en `hybrid_rerank`) et `Q-071` (`hit_at_5=1.0` dans les 3 modes mais refusée en `insufficient_context` partout).
- **LLM-as-a-Judge :** le score `Faithfulness` porte uniquement sur les réponses émises (`n=7` ou `8`) et doit être évalué avec un modèle juge distinct du générateur.

---

## Licence

Distribué sous licence [MIT](LICENSE) — © 2026 Aloys Caleb Oth Bikai.