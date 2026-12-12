from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.core.dependencies import reset_dependencies
from app.main import create_app


def _phase1(pdf_path: Path) -> dict[str, Any]:
    get_settings.cache_clear()
    reset_dependencies()
    app = create_app()
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200, health_resp.text
    health = health_resp.json()
    assert health.get("index_fingerprint"), "Missing index_fingerprint on /health"

    # 1. First upload
    with pdf_path.open("rb") as fh:
        up1 = client.post(
            "/upload",
            files={"file": (pdf_path.name, fh, "application/pdf")},
        )
    assert up1.status_code == 200, up1.text
    u1 = up1.json()
    assert u1["duplicate"] is False
    assert u1["num_chunks"] > 0
    doc_id = u1["document_id"]

    # 2. Scoped grounded QA chat (real BGE-M3 hybrid + rerank + Gemini + calibrated abstention + citations)
    chat1_resp = client.post(
        "/chat",
        json={
            "message": "How does scaled dot-product attention compute weights and why is it scaled by 1/sqrt(d_k)?",
            "document_id": doc_id,
            "retrieval_profile": "english_hybrid_rerank",
        },
    )
    assert chat1_resp.status_code == 200, chat1_resp.text
    c1 = chat1_resp.json()
    trace1 = c1.get("retrieval_metadata") or {}
    assert not c1["abstained"], f"Unexpected abstention on answerable PDF query: {c1}"
    assert len(c1.get("citations", [])) >= 1, "Expected >=1 valid citation on grounded answer"
    assert not trace1.get("invalid_citations"), f"Invalid citations leaked: {trace1}"
    assert trace1.get("response_classification") == "validly_cited"
    assert trace1.get("abstention_calibrated") is True

    # 3. Duplicate upload check
    with pdf_path.open("rb") as fh:
        up_dup = client.post(
            "/upload",
            files={"file": (pdf_path.name, fh, "application/pdf")},
        )
    assert up_dup.status_code == 200, up_dup.text
    u_dup = up_dup.json()
    assert u_dup["duplicate"] is True
    assert u_dup["document_id"] == doc_id

    # 4. Forced reindex check
    with pdf_path.open("rb") as fh:
        up_reidx = client.post(
            "/upload?force_reindex=true",
            files={"file": (pdf_path.name, fh, "application/pdf")},
        )
    assert up_reidx.status_code == 200, up_reidx.text
    u_re = up_reidx.json()
    assert u_re["duplicate"] is False
    assert u_re["document_id"] == doc_id
    assert u_re["num_chunks"] == u1["num_chunks"]

    health_after = client.get("/health").json()
    assert health_after["indexed_documents"] == 1

    return {
        "health_before": health,
        "upload_first": {
            "document_id": u1["document_id"],
            "num_chunks": u1["num_chunks"],
            "parser_type": u1["parser_type"],
            "duplicate": u1["duplicate"],
        },
        "chat_phase1": {
            "type": c1["type"],
            "abstained": c1["abstained"],
            "num_citations": len(c1["citations"]),
            "citation_ids": [c["citation_id"] for c in c1["citations"]],
            "answer_preview": c1["answer"][:240],
            "response_classification": trace1.get("response_classification"),
            "abstention_profile_id": trace1.get("abstention_profile_id"),
            "abstention_calibrated": trace1.get("abstention_calibrated"),
            "citation_repair_attempted": trace1.get("citation_repair_attempted"),
            "latencies_ms": trace1.get("latencies_ms"),
        },
        "upload_duplicate": {
            "duplicate": u_dup["duplicate"],
            "document_id": u_dup["document_id"],
            "num_chunks": u_dup["num_chunks"],
        },
        "upload_force_reindex": {
            "duplicate": u_re["duplicate"],
            "document_id": u_re["document_id"],
            "num_chunks": u_re["num_chunks"],
            "indexed_documents_after": health_after["indexed_documents"],
        },
    }


def _phase2_restart(document_id: str) -> dict[str, Any]:
    get_settings.cache_clear()
    reset_dependencies()
    app = create_app()
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200, health_resp.text
    health = health_resp.json()
    assert health["indexed_documents"] == 1, f"Expected 1 persisted doc after restart, got {health}"

    chat2_resp = client.post(
        "/chat",
        json={
            "message": "How many identical layers do the Transformer encoder and decoder stacks have?",
            "document_id": document_id,
            "retrieval_profile": "english_hybrid_rerank",
        },
    )
    assert chat2_resp.status_code == 200, chat2_resp.text
    c2 = chat2_resp.json()
    trace2 = c2.get("retrieval_metadata") or {}
    assert not c2["abstained"], f"Unexpected abstention after process restart: {c2}"
    assert len(c2.get("citations", [])) >= 1
    assert not trace2.get("invalid_citations")
    assert trace2.get("response_classification") == "validly_cited"

    return {
        "health_after_restart": health,
        "chat_after_restart": {
            "type": c2["type"],
            "abstained": c2["abstained"],
            "num_citations": len(c2["citations"]),
            "citation_ids": [c["citation_id"] for c in c2["citations"]],
            "answer_preview": c2["answer"][:240],
            "response_classification": trace2.get("response_classification"),
            "abstention_profile_id": trace2.get("abstention_profile_id"),
            "abstention_calibrated": trace2.get("abstention_calibrated"),
            "latencies_ms": trace2.get("latencies_ms"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run live end-to-end runtime smoke test including process-restart recovery."
    )
    parser.add_argument("--pdf", type=Path, default=Path("data/sample_pdfs/vaswani2017_attention.pdf"))
    parser.add_argument("--out-json", type=Path, default=Path("reports/validation/live_runtime_smoke.json"))
    parser.add_argument("--internal-worker", choices=["phase1", "phase2"], default=None)
    parser.add_argument("--document-id", default=None)
    parser.add_argument("--worker-out", type=Path, default=None)
    args = parser.parse_args()

    if args.internal_worker == "phase1":
        res = _phase1(args.pdf)
        assert args.worker_out is not None
        args.worker_out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return

    if args.internal_worker == "phase2":
        assert args.document_id
        assert args.worker_out is not None
        res = _phase2_restart(args.document_id)
        args.worker_out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return

    if not args.pdf.exists():
        raise FileNotFoundError(f"Sample PDF missing: {args.pdf}")

    work_dir = Path(tempfile.mkdtemp(prefix="paperlens_live_smoke_", dir=".cache"))
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["CHROMA_PERSIST_DIR"] = str(work_dir / "chroma")
    env["BM25_INDEX_DIR"] = str(work_dir / "bm25")
    env["DOCUMENT_REGISTRY_PATH"] = str(work_dir / "registry.sqlite3")
    env["TEMP_UPLOAD_DIR"] = str(work_dir / "uploads")
    env["ENABLE_QUERY_REWRITE"] = "false"

    p1_out = work_dir / "phase1.json"
    p2_out = work_dir / "phase2.json"

    try:
        subprocess.run(
            [
                sys.executable,
                __file__,
                "--pdf",
                str(args.pdf),
                "--internal-worker",
                "phase1",
                "--worker-out",
                str(p1_out),
            ],
            env=env,
            check=True,
        )
        p1_data = json.loads(p1_out.read_text(encoding="utf-8"))
        doc_id = p1_data["upload_first"]["document_id"]

        subprocess.run(
            [
                sys.executable,
                __file__,
                "--internal-worker",
                "phase2",
                "--document-id",
                doc_id,
                "--worker-out",
                str(p2_out),
            ],
            env=env,
            check=True,
        )
        p2_data = json.loads(p2_out.read_text(encoding="utf-8"))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    final_report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "status": "PASSED",
        "sample_pdf": str(args.pdf),
        "phase1_ingest_chat_dedup_reindex": p1_data,
        "phase2_cold_restart_recovery": p2_data,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    print(f"Live runtime smoke test PASSED -> {args.out_json}")


if __name__ == "__main__":
    main()
