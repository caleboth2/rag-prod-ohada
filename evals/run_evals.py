import argparse
import asyncio
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from evals.metrics import (
    ModeBenchmarkSummary,
    QuestionEvalRecord,
    compute_retrieval_scores,
    evaluate_faithfulness,
    evaluate_single_prediction,
    summarize_mode_results,
)
from evals.schema import GoldenDataset, GoldenQuestion, QuestionCategory
from src.core.config import Settings, get_settings
from src.core.inference import IndustrialInferenceClient
from src.generation.generator import GroundedRAGGenerator
from src.generation.schemas import ConfidenceStatus
from src.retrieval.retriever import HybridRerankRetriever, RetrievalMode
from src.retrieval.vector_store import OhadaVectorStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("evals")


def render_markdown_report(
    summaries: list[ModeBenchmarkSummary],
    dataset_version: str,
    corpus_description: str,
) -> str:
    """Génère un rapport Markdown prêt à être intégré dans le README.md."""
    timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Benchmark RAG Industriel OHADA — Évaluation Comparative",
        "",
        f"- **Date d'exécution :** {timestamp}",
        f"- **Dataset :** v{dataset_version} ({corpus_description})",
        f"- **Questions évaluées par mode :** {summaries[0].total_questions if summaries else 0}",
        "",
        "## Tableau Comparatif des Architectures",
        "",
        (
            "| Architecture | Hit Rate@5 | Recall@5 | Multi-Hop Recall@5 | "
            "Refus Hors Corpus | Citations Certifiées | Faithfulness | Latence P50 | Latence P95 |"
        ),
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        faith_str = f"{s.avg_faithfulness:.1%}" if s.avg_faithfulness is not None else "N/A"
        lines.append(
            f"| `{s.mode.value}` | {s.hit_rate_at_5:.1%} | {s.recall_at_5:.1%} | "
            f"{s.multi_hop_recall_at_5:.1%} | {s.out_of_scope_refusal_rate:.1%} | "
            f"{s.citation_grounding_rate:.1%} | {faith_str} | "
            f"{s.latency_p50_ms:.0f} ms | {s.latency_p95_ms:.0f} ms |"
        )
    lines.extend(
        [
            "",
            "## Légende des Métriques",
            "- **Hit Rate@5 :** Proportion de questions répondables où au moins 1 page source "
            "attendue apparaît dans le Top 5.",
            "- **Recall@5 :** Proportion moyenne des pages sources attendues retrouvées dans "
            "le Top 5 (strict sur les questions multi-sauts).",
            "- **Refus Hors Corpus :** Taux de blocage propre (`insufficient_context`) sur les "
            "questions pièges hors domaine.",
            "- **Citations Certifiées :** Réponses validées à 100 % par le pare-feu déterministe "
            "(zéro citation inventée).",
            "- **Faithfulness :** Score d'audit LLM-as-a-Judge vérifiant l'absence "
            "d'extrapolation hors contexte.",
        ]
    )
    return "\n".join(lines) + "\n"


def _load_checkpoint(checkpoint_path: Path) -> dict[tuple[str, str], QuestionEvalRecord]:
    """Charge les résultats déjà persistés pour reprendre sans perte après un 429."""
    cache: dict[tuple[str, str], QuestionEvalRecord] = {}
    if not checkpoint_path.exists():
        return cache
    for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = QuestionEvalRecord.model_validate_json(line)
        cache[(rec.mode.value, rec.question_id)] = rec
    return cache


def _append_checkpoint(checkpoint_path: Path, record: QuestionEvalRecord) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint_path.open("a", encoding="utf-8") as fh:
        fh.write(record.model_dump_json() + "\n")


async def evaluate_mode(
    mode: RetrievalMode,
    questions: list[GoldenQuestion],
    retriever: HybridRerankRetriever,
    generator: GroundedRAGGenerator,
    inference_client: IndustrialInferenceClient,
    checkpoint_path: Path,
    cached_records: dict[tuple[str, str], QuestionEvalRecord],
    run_judge: bool = True,
    retrieval_only: bool = False,
    delay_seconds: float = 0.0,
) -> tuple[ModeBenchmarkSummary, list[QuestionEvalRecord]]:
    """Exécute le benchmark pour un mode avec sauvegarde incrémentale question par question."""
    records: list[QuestionEvalRecord] = []
    for idx, item in enumerate(questions, start=1):
        cache_key = (mode.value, item.id)
        if cache_key in cached_records:
            records.append(cached_records[cache_key])
            continue

        retrieval_res = await retriever.retrieve(query=item.question, mode=mode)

        if retrieval_only:
            hit_at_5, recall_at_5 = compute_retrieval_scores(item, retrieval_res.chunks)
            has_chunks = len(retrieval_res.chunks) > 0
            refusal_ok = (
                not has_chunks if item.category == QuestionCategory.OUT_OF_SCOPE else None
            )
            record = QuestionEvalRecord(
                question_id=item.id,
                category=item.category,
                mode=mode,
                hit_at_5=hit_at_5,
                recall_at_5=recall_at_5,
                refusal_correct=refusal_ok,
                citation_grounded=None,
                faithfulness_score=None,
                faithfulness_reason=None,
                confidence_status=(
                    ConfidenceStatus.ANSWERED
                    if has_chunks
                    else ConfidenceStatus.INSUFFICIENT_CONTEXT
                ),
                total_latency_ms=retrieval_res.latency_ms,
                predicted_answer="[RETRIEVAL_ONLY]",
            )
        else:
            rag_res = await generator.generate(
                question=item.question,
                retrieval_result=retrieval_res,
            )
            verdict = None
            if run_judge and rag_res.confidence_status == ConfidenceStatus.ANSWERED:
                verdict = await evaluate_faithfulness(
                    inference_client=inference_client,
                    question=item.question,
                    answer=rag_res.answer,
                    retrieved_chunks=retrieval_res.chunks,
                )
            record = evaluate_single_prediction(
                item=item,
                mode=mode,
                retrieved_chunks=retrieval_res.chunks,
                rag_response=rag_res,
                faithfulness=verdict,
            )

        records.append(record)
        cached_records[cache_key] = record
        _append_checkpoint(checkpoint_path, record)

        if idx % 5 == 0 or idx == len(questions):
            logger.info("[%s] Progression : %d / %d questions", mode.value, idx, len(questions))
        if delay_seconds > 0 and idx < len(questions):
            await asyncio.sleep(delay_seconds)

    summary = summarize_mode_results(mode=mode, records=records)
    return summary, records


async def run_benchmark(
    dataset_path: Path,
    report_path: Path,
    results_json_path: Path,
    modes: list[RetrievalMode],
    limit: int | None = None,
    run_judge: bool = True,
    retrieval_only: bool = False,
    no_resume: bool = False,
    delay_seconds: float = 0.5,
    settings: Settings | None = None,
) -> list[ModeBenchmarkSummary]:
    active_settings = settings or get_settings()
    raw_data = json.loads(dataset_path.read_text(encoding="utf-8"))
    dataset = GoldenDataset.model_validate(raw_data)
    questions = dataset.items[:limit] if limit else dataset.items

    checkpoint_path = results_json_path.with_suffix(".checkpoint.jsonl")
    if no_resume and checkpoint_path.exists():
        checkpoint_path.unlink()
    cached_records = {} if no_resume else _load_checkpoint(checkpoint_path)

    logger.info(
    "Démarrage du benchmark (%d questions | modes=%s | "
    "retrieval_only=%s | judge=%s | cache=%d)",
    len(questions),
    [m.value for m in modes],
    retrieval_only,
    run_judge and not retrieval_only,
    len(cached_records),
)

    summaries: list[ModeBenchmarkSummary] = []
    all_records: list[QuestionEvalRecord] = []

    async with IndustrialInferenceClient(active_settings) as inference_client:
        store = OhadaVectorStore(settings=active_settings, inference_client=inference_client)
        try:
            retriever = HybridRerankRetriever(
                vector_store=store,
                inference_client=inference_client,
                settings=active_settings,
            )
            generator = GroundedRAGGenerator(
                inference_client=inference_client,
                settings=active_settings,
            )
            for mode in modes:
                summary, mode_records = await evaluate_mode(
                    mode=mode,
                    questions=questions,
                    retriever=retriever,
                    generator=generator,
                    inference_client=inference_client,
                    checkpoint_path=checkpoint_path,
                    cached_records=cached_records,
                    run_judge=run_judge,
                    retrieval_only=retrieval_only,
                    delay_seconds=delay_seconds,
                )
                summaries.append(summary)
                all_records.extend(mode_records)
        finally:
            await store.close()

    report_path.parent.mkdir(parents=True, exist_ok=True)
    md_content = render_markdown_report(
        summaries=summaries,
        dataset_version=dataset.version,
        corpus_description=dataset.corpus_description,
    )
    report_path.write_text(md_content, encoding="utf-8")

    payload = {
        "summaries": [s.model_dump() for s in summaries],
        "records": [r.model_dump() for r in all_records],
    }
    results_json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("[OK] Rapport généré : %s", report_path)
    logger.info("[OK] Détails JSON sauvegardés : %s", results_json_path)
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Exécute le benchmark comparatif RAG (Evals)")
    parser.add_argument("--dataset", type=Path, default=Path("evals/golden_dataset.json"))
    parser.add_argument("--report", type=Path, default=Path("evals/benchmark_report.md"))
    parser.add_argument(
        "--output-json", type=Path, default=Path("evals/benchmark_results.json")
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=[m.value for m in RetrievalMode],
        default=[
            RetrievalMode.DENSE_ONLY.value,
            RetrievalMode.HYBRID_RRF.value,
            RetrievalMode.HYBRID_RERANK.value,
        ],
    )
    parser.add_argument("--limit", type=int, default=None, help="Limite le nombre de questions")
    parser.add_argument("--skip-judge", action="store_true", help="Désactive le LLM-as-a-Judge")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Évalue uniquement Qdrant + Reranker (0 appel LLM)",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore le checkpoint existant et relance depuis zéro",
    )
    parser.add_argument("--delay", type=float, default=0.5, help="Pause (s) entre les questions")
    args = parser.parse_args()

    selected_modes = [RetrievalMode(m) for m in args.modes]
    asyncio.run(
        run_benchmark(
            dataset_path=args.dataset,
            report_path=args.report,
            results_json_path=args.output_json,
            modes=selected_modes,
            limit=args.limit,
            run_judge=not args.skip_judge,
            retrieval_only=args.retrieval_only,
            no_resume=args.no_resume,
            delay_seconds=args.delay,
        )
    )


if __name__ == "__main__":
    main()
