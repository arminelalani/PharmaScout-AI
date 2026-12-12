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

    callback = MetricsCallback()

    model = ChatOpenAI(
        model=os.getenv(
            "OPENAI_MODEL",
            "gpt-4.1-mini"
        ),
        temperature=0,
        timeout=120,
        max_retries=2,
        callbacks=[callback]
    )

    engine = Engine(model)

    profile = json.loads(
        Path("profile.json").read_text()
    )

    state = {
        "profile": profile,
        "mode": "agentic",
        "draft": {
            "gaps": [],
            "ideas": [
                {
                    "title": (
                        "Clinical prediction of MRONJ "
                        "after tooth extraction"
                    ),
                    "hypothesis": (
                        "Clinical variables can predict "
                        "post-extraction MRONJ risk."
                    ),
                    "method": "Clinical machine learning",
                    "rationale": [],
                    "data_requirements": [
                        "Patient-level clinical data",
                        "Medication history",
                        "Tooth extraction history",
                        "MRONJ outcome"
                    ]
                },
                {
                    "title": (
                        "Multimodal prediction of MRONJ "
                        "after tooth extraction"
                    ),
                    "hypothesis": (
                        "Combining clinical and imaging "
                        "data may improve risk prediction."
                    ),
                    "method": "Multimodal machine learning",
                    "rationale": [],
                    "data_requirements": [
                        "Patient-level clinical data",
                        "Medication history",
                        "Dental radiographs",
                        "Tooth extraction history",
                        "MRONJ outcome"
                    ]
                }
            ]
        }
    }

    start = time.perf_counter()

    result = await engine.dataset_discovery(state)

    traces = [
        trace
        for discovery in result["dataset_discovery"]
        for trace in discovery["search_trace"]
    ]

    cache_hits = sum(
        t.get("cached") is True
        for t in traces
    )

    cache_misses = sum(
        t.get("cached") is False
        for t in traces
    )

    metrics = {
        "runtime_seconds": round(
            time.perf_counter() - start, 2
        ),
        "search_calls": len(traces),
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "cache_hit_rate": round(
            cache_hits / max(len(traces), 1), 4
        ),
        "cache_entries": len(engine.dataset_cache),
        **callback.summary()
    }

    print("\nIntegration metrics:")

    print(json.dumps(metrics, indent=2))

    print("\nDataset status:")

    print(json.dumps(
        result["dataset_status"],
        indent=2
    ))

    output = Path(
        "reports_v4/dataset_integration_test.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output.write_text(
        json.dumps(
            {
                "result": result,
                "metrics": metrics
            },
            indent=2,
            ensure_ascii=False
        )
    )

    print("\nSaved to:", output)


if __name__ == "__main__":

    asyncio.run(main())