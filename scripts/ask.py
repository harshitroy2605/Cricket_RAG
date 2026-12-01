"""Ask the rules assistant a question from the command line.

    uv run python scripts/ask.py "Can a bowler bowl underarm in a T20I?"
    uv run python scripts/ask.py "How many overs in a day of a five-day Test?" --sources

Needs Qdrant running (docker compose up -d qdrant) and TU_GROQ_API_KEY in .env.
"""

import argparse

from third_umpire.rag.generation import RulesQA


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--format", choices=["test", "odi", "t20i"], help="override detection")
    ap.add_argument("--sources", action="store_true", help="print the retrieved sources")
    args = ap.parse_args()

    qa = RulesQA.from_config()
    r = qa.ask(args.question, fmt=args.format)
    print(
        f"\nQ: {r.question}\n(format: {r.format or 'any'}"
        f"{', ' + r.variant if r.variant else ''}; retrieval {r.retrieve_ms} ms, "
        f"generation {r.generate_ms} ms, model {r.model})\n"
    )
    print(r.answer + "\n")
    if r.abstained:
        print("[abstained: the sources did not cover the question]")
    for c in r.citations:
        print(f"  [{c.number}] {c.label}")
    if r.invalid_citations:
        print(f"  WARNING: citations pointing to no source: {r.invalid_citations}")
    if args.sources:
        print("\nSources given to the model:")
        for i, d in enumerate(r.sources, 1):
            print(f"\n[{i}] {d.page_content[:400]}")  # content starts with the breadcrumb


if __name__ == "__main__":
    main()
