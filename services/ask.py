"""Command-line question answering using retrieval and evidence abstention."""

from __future__ import annotations

import argparse
import json
import logging

from config.settings import settings
from abstention.service import answer_question


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Answer a support question from the indexed PDF corpus."
    )
    parser.add_argument("question", help="Question to answer")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    arguments = parser.parse_args()

    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    response = answer_question(
        arguments.question,
        top_k=arguments.top_k,
        threshold=arguments.threshold,
    )
    print(json.dumps(response, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
