import asyncio
import json
import os
import time

from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pharmascout import Engine


async def main():

    load_dotenv()

    # Load previous research report
    source = Path("reports_v3/agentic.json")

    report = json.loads(
        source.read_text(encoding="utf-8")
    )

    papers = report["papers"]
    profile = report["profile"]

    print(f"Loaded {len(papers)} papers")

    # Initialize the same LLM
    model = ChatOpenAI(
        model=os.getenv(
            "OPENAI_MODEL", "gpt-4.1-mini"
        ),
        temperature=0.2,
        timeout=180,
        max_retries=2,
        **(
            {"base_url": os.environ["OPENAI_BASE_URL"]}
            if os.getenv("OPENAI_BASE_URL")
            else {}
        )
    )

    engine = Engine(model)

    start = time.perf_counter()

    print("Testing screening and extraction...")

    # Run only the updated component
    checkpoint = Path(
    "reports_v3/evidence_v2_full_checkpoint.json"
)

    if checkpoint.exists():
        saved = json.loads(
            checkpoint.read_text(encoding="utf-8")
        )
        rows = saved["evidence"]
        screening = saved["screening"]
    else:
        rows = []
        screening = []

    completed = {
        item["pmid"] for item in screening
    }

    for i, paper in enumerate(papers, start=1):

        pmid = paper["pmid"]

        if pmid in completed:
            print(f"Skipping completed PMID: {pmid}")
            continue

        print(
            f"Processing paper {i}/{len(papers)}: "
            f"{pmid}",
            flush=True
        )

        try:
            new_rows, new_screening = (
                await engine.screen_extract(
                    [paper],
                    profile
                )
            )

        except Exception as error:

            print(
                f"Failed PMID {pmid}: {error}",
                flush=True
            )
            continue

        rows.extend(new_rows)
        screening.extend(new_screening)
        completed.add(pmid)

        checkpoint.write_text(
            json.dumps(
                {
                    "evidence": rows,
                    "screening": screening
                },
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

        print(f"Saved PMID: {pmid}")

    if len(completed) < len(papers):
        print("Test incomplete. Rerun to resume.")
        return

    result = {
        "profile": profile,
        "papers": papers,
        "screening": screening,
        "evidence": rows,
        "metrics": {
            "papers_loaded": len(papers),
            "papers_included": len(rows),
            "runtime_seconds": round(
                time.perf_counter() - start, 2
            ),
            "llm_calls": engine.calls,
            **engine.usage
        }
    }

    # Save the test results separately
    output = Path(
    "reports_v3/evidence_v2_full_test.json"
)

    output.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\nScreening results:")

    for item in screening:
        print(
            item["pmid"],
            item["relevance"]
        )

    print("\nMetrics:")
    print(json.dumps(result["metrics"], indent=2))

    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    asyncio.run(main())