from __future__ import annotations

import json
from pathlib import Path

from app.core.exceptions import LLMProviderError
from app.domain.models import DocumentChunk, RetrievedChunk
from app.evaluation.qasper import QasperDatasetSplit, QasperQuestion
from app.evaluation.runner import (
    AblationExperimentConfig,
    BenchmarkRunner,
    run_stage2_qa_for_config,
)
from app.services.llm_provider import LLMResponse


def _synthetic_split(name: str = "test") -> QasperDatasetSplit:
    papers = {
        "p1": {
            "id": "p1",
            "title": "Hybrid RAG Evaluation",
            "abstract": "We propose HybridSearch using BGE-M3 and RRF.",
            "full_text": [
                {
                    "section_name": "Method",
                    "paragraphs": [
                        "HybridSearch fuses dense BGE-M3 embeddings and BM25 using RRF with k=60."
                    ],
                }
            ],
            "figures_and_tables": [],
        }
    }
    questions = [
        QasperQuestion(
            question_id="q1",
            paper_id="p1",
            paper_title="Hybrid RAG Evaluation",
            question="Which fusion method does HybridSearch use?",
            reference_answers=["RRF with k=60"],
            annotated_evidence=[
                "HybridSearch fuses dense BGE-M3 embeddings and BM25 using RRF with k=60."
            ],
            unanswerable=False,
        ),
        QasperQuestion(
            question_id="q2",
            paper_id="p1",
            paper_title="Hybrid RAG Evaluation",
            question="What was the training batch size?",
            reference_answers=[],
            annotated_evidence=[],
            unanswerable=True,
        ),
    ]
    return QasperDatasetSplit(
        split_name=name,
        total_papers=1,
        total_questions=2,
        answerable_count=1,
        unanswerable_count=1,
        paper_ids=["p1"],
        questions=questions,
        papers=papers,
    )


class _HashEmbedder:
    def __init__(self, model_name: str, dim: int = 16) -> None:
        self.model_name = model_name
        self.dimension = dim
        self.device = "cpu"
        self.load_time_ms = 1.5

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        for tok in text.lower().split():
            vec[sum(ord(ch) for ch in tok) % self.dimension] += 1.0
        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        return [x / norm for x in vec]

    def unload(self) -> None:
        return None


class _FakeReranker:
    load_time_ms = 2.0

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int):
        out = [
            c.model_copy(update={"rerank_score": 0.9 - idx * 0.1, "final_score": 0.9 - idx * 0.1, "final_rank": idx + 1})
            for idx, c in enumerate(candidates[:top_k])
        ]
        return out, 1.2

    def unload(self) -> None:
        return None


async def test_benchmark_runner_counts_failed_requests_without_dropping_them():
    split = _synthetic_split("test")
    sample_chunk = DocumentChunk(
        chunk_id="c1",
        document_id="p1",
        document_title="Hybrid RAG Evaluation",
        text="HybridSearch fuses dense BGE-M3 embeddings and BM25 using RRF with k=60.",
        section_path=["Method"],
        chunk_index=0,
    )
    candidates_by_qid = {
        "q1": [RetrievedChunk(chunk=sample_chunk, final_score=0.9, final_rank=1)],
        "q2": [RetrievedChunk(chunk=sample_chunk, final_score=0.4, final_rank=1)],
    }

    class _FlakyLLM:
        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
            self.calls += 1
            if self.calls == 2:
                raise LLMProviderError("HTTP 429 rate limit exceeded")
            return LLMResponse(
                content="HybridSearch uses RRF with k=60 [C1].",
                model="gemini-3.5-flash-lite",
                provider="openai_compatible",
                prompt_tokens=100,
                completion_tokens=12,
                latency_ms=15.0,
            )

    summary = await run_stage2_qa_for_config(
        config_name="E_hybrid_rerank",
        questions=split.questions,
        candidates_by_qid=candidates_by_qid,
        llm_provider=_FlakyLLM(),
        abstention_threshold=None,
    )

    assert summary["total_questions"] == 2
    assert summary["attempted_llm_requests"] == 2
    assert summary["failed_requests"] == 1
    assert len(summary["failures"]) == 1
    assert summary["failures"][0]["question_id"] == "q2"
    assert summary["answerable_token_f1"] > 0.5
    assert summary["citation_id_validity_rate"] == 1.0


def test_benchmark_runner_stage1_retrieval_and_artifacts(tmp_path: Path):
    dev_split = _synthetic_split("dev")
    test_split = _synthetic_split("test")

    runner = BenchmarkRunner(
        work_dir=tmp_path / "bench_work",
        embedding_factory=lambda name, **kw: _HashEmbedder(name),
        reranker_factory=lambda name, **kw: _FakeReranker(),
    )
    configs = [
        AblationExperimentConfig(
            name="A_baseline",
            retrieval_mode="dense",
            embedding_model="all-MiniLM-L6-v2",
            reranker_enabled=False,
        ),
        AblationExperimentConfig(
            name="C_bm25",
            retrieval_mode="sparse",
            embedding_model=None,
            reranker_enabled=False,
        ),
        AblationExperimentConfig(
            name="E_hybrid_rerank",
            retrieval_mode="hybrid",
            embedding_model="BAAI/bge-m3",
            reranker_enabled=True,
        ),
    ]

    stage1 = runner.run_stage1_suite(
        dev_split=dev_split,
        test_split=test_split,
        ablation_configs=configs,
        final_top_k=5,
        run_chunking_study=True,
    )

    assert len(stage1["chunking_study"]) == 3
    assert set(stage1["ablation_results"].keys()) == {"A_baseline", "C_bm25", "E_hybrid_rerank"}
    assert "recall@5" in stage1["ablation_results"]["A_baseline"]["paper_scoped_metrics"]
    assert "corpus_wide_metrics" in stage1["ablation_results"]["A_baseline"]
    assert stage1["ablation_results"]["E_hybrid_rerank"]["calibrated_threshold"] is not None

    out_json = tmp_path / "report.json"
    out_md = tmp_path / "report.md"
    runner.save_reports(stage1, json_path=out_json, md_path=out_md)
    assert out_json.exists() and out_md.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert "environment" in loaded
