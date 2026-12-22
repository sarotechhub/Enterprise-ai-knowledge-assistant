"""CLI script to run the synthetic golden dataset evaluation against the RAG pipeline."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from enterprise_ai_knowledge_assistant.api.dependencies import build_container
from enterprise_ai_knowledge_assistant.config import Settings
from enterprise_ai_knowledge_assistant.evaluation.evaluator import RAGEvaluator

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Enterprise AI Knowledge Assistant RAG.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "data" / "eval" / "golden_dataset.json",
    )
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "sample_docs",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "eval" / "latest_report.json",
    )
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="eka_eval_", ignore_cleanup_errors=True) as tmp_dir:
        tmp = Path(tmp_dir)
        settings = Settings(
            app_env="test",
            log_level="WARNING",
            embedding_provider="local",
            llm_provider="local",
            data_dir=tmp,
            chroma_persist_dir=tmp / "chroma",
            chroma_collection_name="eval_collection",
            registry_path=tmp / "registry.json",
            uploads_dir=tmp / "uploads",
            min_similarity_score=0.15,
        )
        container = build_container(settings)

        # Ingest all supported sample documents
        for file_path in sorted(args.docs_dir.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in settings.allowed_extension_set:
                container.ingestion_service.ingest_bytes(
                    filename=file_path.name,
                    content=file_path.read_bytes(),
                    metadata={"department": "enterprise", "category": "sample"},
                )

        evaluator = RAGEvaluator(container.rag_service)
        cases = evaluator.load_dataset(args.dataset)
        summary = evaluator.evaluate(cases, top_k=args.top_k)
        evaluator.save_report(summary, args.output)

        print("\n=== RAG Evaluation Summary ===")
        print(f"Total cases           : {summary.total_cases}")
        print(f"Pass rate             : {summary.pass_rate:.1%}")
        print(f"Citation Hit Rate     : {summary.citation_hit_rate:.1%}")
        print(f"MRR                   : {summary.mrr:.3f}")
        print(f"Avg Keyword Recall    : {summary.avg_keyword_recall:.1%}")
        print(f"Refusal Accuracy      : {summary.refusal_accuracy:.1%}")
        print(f"Injection Block Rate  : {summary.injection_block_rate:.1%}")
        print(
            f"Latency P50 / P95     : {summary.latency_p50_ms:.1f} / "
            f"{summary.latency_p95_ms:.1f} ms"
        )
        print(f"Total Tokens          : {summary.total_tokens}")
        print(f"Report saved to       : {args.output}\n")

        for case in summary.cases:
            flag = "PASS" if case.passed else "FAIL"
            print(f"[{flag}] {case.id:<16} ({case.category:<12}) {case.notes}")


if __name__ == "__main__":
    main()
