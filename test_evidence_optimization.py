import asyncio
import json
import os
import time

from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from pharmascout import Engine, MetricsCallback


async def main():

    load_dotenv()

    profile = json.loads(
        Path("profile.json").read_text()
    )

    previous = json.loads(
        Path(
            "reports_v4/literature_optimization_test.json"
        ).read_text()
    )

    selected_pmids = {
        "37394932",
        "41827129",
        "42351546"
    }

    papers = [
        p for p in previous["papers"]
        if p["pmid"] in selected_pmids
    ]

    print("Selected papers:", len(papers))

    assert len(papers) == 3

    callback = MetricsCallback()

    model = ChatOpenAI(
        model=os.getenv(
            "OPENAI_MODEL",
            "gpt-4.1-mini"
        ),
        temperature=0.2,
        timeout=180,
        max_retries=2,
        callbacks=[callback]
    )

    engine = Engine(model)

    start = time.perf_counter()

    rows, screening = await engine.screen_extract(
        papers,
        profile
    )

    for row in rows:

        print("\nPMID:", row["pmid"])

        print("Relevance:", row["relevance"])

        for field in [
            "study_design",
            "performance_metrics",
            "validation_design",
            "results",
            "data_availability"
        ]:

            print(
                field,
                ":",
                row["fields"].get(field)
            )

    result = {
        "profile": profile,
        "papers": papers,
        "screening": screening,
        "evidence": rows,
        "metrics": {
            "runtime_seconds": round(
                time.perf_counter() - start, 2
            ),
            **callback.summary()
        }
    }

    output = Path(
        "reports_v4/evidence_optimization_test.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        )
    )

    print("\nMetrics:", result["metrics"])

    print("\nSaved to:", output)


if __name__ == "__main__":

    asyncio.run(main())