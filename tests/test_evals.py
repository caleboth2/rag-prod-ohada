import json

import httpx
import pytest
import respx

from evals.metrics import (
    FaithfulnessVerdict,
    compute_percentile,
    compute_retrieval_scores,
    evaluate_faithfulness,
    evaluate_single_prediction,
    summarize_mode_results,
)
from evals.run_evals import render_markdown_report
from evals.schema import ExpectedCitation, GoldenQuestion, QuestionCategory
from src.core.config import Settings
from src.core.inference import IndustrialInferenceClient
from src.generation.schemas import ConfidenceStatus, RAGResponse, VerifiedCitation
from src.retrieval.retriever import RetrievalMode, RetrievedChunk


def _chunk(doc: str, page: int, text: str = "Texte juridique source.") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"id-{doc}-{page}",
        doc_name=doc,
        page_number=page,
        section_title="Section test",
        article_ref="Article 1",
        raw_text=text,
        text=text,
        retrieval_score=0.8,
        rerank_score=0.9,
    )


def test_retrieval_scores_distinguish_hit_from_multi_hop_recall():
    mh_question = GoldenQuestion(
        id="Q-071",
        category=QuestionCategory.MULTI_HOP,
        question="Question croisant deux pages distinctes du code ?",
        is_answerable=True,
        expected_answer="Réponse croisée complète.",
        expected_citations=[
            ExpectedCitation(
                doc_name="AUSCGIE-2014_fr.pdf",
                page_number=14,
                evidence_quote="Extrait preuve numéro un",
            ),
            ExpectedCitation(
                doc_name="AUSCGIE-2014_fr.pdf",
                page_number=37,
                evidence_quote="Extrait preuve numéro deux",
            ),
        ],
    )

    # 1 seule des 2 pages attendues est retrouvée -> Hit@5 = 1.0, mais Recall@5 = 0.5
    hit, recall = compute_retrieval_scores(
        mh_question,
        [_chunk("AUSCGIE-2014_fr.pdf", 14), _chunk("AUSCGIE-2014_fr.pdf", 99)],
    )
    assert hit == pytest.approx(1.0)
    assert recall == pytest.approx(0.5)

    # Les 2 pages sont retrouvées -> Hit@5 = 1.0, Recall@5 = 1.0
    hit_full, recall_full = compute_retrieval_scores(
        mh_question,
        [_chunk("AUSCGIE-2014_fr.pdf", 37), _chunk("AUSCGIE-2014_fr.pdf", 14)],
    )
    assert hit_full == pytest.approx(1.0)
    assert recall_full == pytest.approx(1.0)


def test_summary_and_markdown_report_generation():
    q_fact = GoldenQuestion(
        id="Q-001",
        category=QuestionCategory.FACTUAL,
        question="Quel est le délai légal de prescription ?",
        is_answerable=True,
        expected_answer="Cinq ans.",
        expected_citations=[
            ExpectedCitation(
                doc_name="AUSCGIE-2014_fr.pdf",
                page_number=37,
                evidence_quote="se prescrit par trois ans",
            )
        ],
    )
    q_oos = GoldenQuestion(
        id="Q-086",
        category=QuestionCategory.OUT_OF_SCOPE,
        question="Quel est le taux de TVA sur la crypto ?",
        is_answerable=False,
        expected_answer="Non présent.",
        expected_citations=[],
    )

    rec_fact = evaluate_single_prediction(
        item=q_fact,
        mode=RetrievalMode.HYBRID_RERANK,
        retrieved_chunks=[_chunk("AUSCGIE-2014_fr.pdf", 37)],
        rag_response=RAGResponse(
            question=q_fact.question,
            confidence_status=ConfidenceStatus.ANSWERED,
            answer="Le délai est de trois ans.",
            citations=[
                VerifiedCitation(
                    chunk_id="id-1",
                    doc_name="AUSCGIE-2014_fr.pdf",
                    page_number=37,
                    section_title="Action",
                    quote="se prescrit par trois ans",
                )
            ],
            retrieval_latency_ms=30.0,
            generation_latency_ms=220.0,
        ),
        faithfulness=FaithfulnessVerdict(score=1.0, reasoning="Fidèle au texte."),
    )

    rec_oos = evaluate_single_prediction(
        item=q_oos,
        mode=RetrievalMode.HYBRID_RERANK,
        retrieved_chunks=[],
        rag_response=RAGResponse(
            question=q_oos.question,
            confidence_status=ConfidenceStatus.INSUFFICIENT_CONTEXT,
            answer="Information non présente.",
            citations=[],
            retrieval_latency_ms=20.0,
            generation_latency_ms=0.0,
        ),
    )

    summary = summarize_mode_results(RetrievalMode.HYBRID_RERANK, [rec_fact, rec_oos])
    assert summary.hit_rate_at_5 == pytest.approx(1.0)
    assert summary.recall_at_5 == pytest.approx(1.0)
    assert summary.out_of_scope_refusal_rate == pytest.approx(1.0)
    assert summary.citation_grounding_rate == pytest.approx(1.0)
    assert summary.avg_faithfulness == pytest.approx(1.0)
    assert compute_percentile([10.0, 20.0, 30.0, 40.0, 100.0], 95.0) == pytest.approx(88.0)

    report = render_markdown_report([summary], "1.0.0", "Corpus OHADA")
    assert "| `hybrid_rerank` | 100.0% | 100.0% |" in report


@respx.mock
async def test_evaluate_faithfulness_calls_structured_judge():
    settings = Settings(
        llm_base_url="http://mock-vllm:8001/v1",
        llm_api_key="test-key",
        llm_model="Qwen/Qwen2.5-14B-Instruct",
        embedding_base_url="http://mock-tei:8002/v1",
        embedding_model="BAAI/bge-m3",
        reranker_base_url="http://mock-rerank:8003/rerank",
        reranker_model="BAAI/bge-reranker-v2-m3",
    )

    respx.post("http://mock-vllm:8001/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"score": 1.0, "reasoning": "Affirmation exacte."}
                            )
                        }
                    }
                ]
            },
        )
    )

    async with IndustrialInferenceClient(settings) as client:
        verdict = await evaluate_faithfulness(
            inference_client=client,
            question="Quel est le délai ?",
            answer="Le délai est de 30 jours.",
            retrieved_chunks=[_chunk("AUSCGIE-2014_fr.pdf", 37, "Délai de trente (30) jours.")],
        )

    assert verdict.score == pytest.approx(1.0)
