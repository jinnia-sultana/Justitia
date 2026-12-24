"""Optional live LLM extraction runner for an ingested case workspace (Milestone 3.3).

Requires `LLM_API_KEY` (OpenRouter ZDR) or a local OpenAI-compatible `LLM_BASE_URL`.
Emits metadata-only summary counts (zero case text, NFR-05).

Usage:
    python -m backend.cases.run_demo_extraction --case-id demo_m32_major_sinha --user-id USER_ID
"""

from __future__ import annotations

import argparse
import json

from backend.cases.extractor import CaseExtractor
from backend.db.connection import close_pool


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live per-passage LLM extraction.")
    parser.add_argument("--case-id", required=True, help="Target case_id already ingested in Postgres.")
    parser.add_argument("--user-id", required=True, help="An advocate on the case; the extraction acts as them.")
    parser.add_argument("--max-passages", type=int, default=None, help="Optional step limit.")
    parser.add_argument("--max-tokens", type=int, default=None, help="Optional token budget.")
    parser.add_argument("--force", action="store_true", help="Re-extract even completed passages.")
    args = parser.parse_args()

    try:
        extractor = CaseExtractor(
            max_passages_per_run=args.max_passages,
            max_tokens_budget=args.max_tokens,
            user_id=args.user_id,
        )
        summary = extractor.extract_case(
            args.case_id,
            resume=not args.force,
            force=args.force,
        )
        print(json.dumps(summary.model_dump(mode="json"), indent=2))
    finally:
        close_pool()


if __name__ == "__main__":
    main()
