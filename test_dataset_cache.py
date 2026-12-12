import asyncio
import json
import os
import time

from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from dataset_agent import discover_datasets
from pharmascout import MetricsCallback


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

    requirements = {
        "topic": "MRONJ prediction after tooth extraction",
        "prediction_unit": "patient",
        "outcome": "MRONJ occurrence",
        "required_features": [
            "age",
            "antiresorptive medication exposure",
            "tooth extraction"
        ],
        "required_modalities": [
            "clinical data"
        ],
        "index_event": "tooth extraction",
        "prediction_horizon": "12 months",
        "data_access": "public datasets only"
    }

    shared_cache = {}

    results = []

    for run in range(2):

        print(f"\n========== RUN {run + 1} ==========")

        start = time.perf_counter()

        result = await discover_datasets(
            model,
            requirements,
            shared_cache=shared_cache
        )

        trace = result["search_trace"]

        cache_hits = sum(
            1 for item in trace
            if item.get("cached") is True
        )

        cache_misses = sum(
            1 for item in trace
            if item.get("cached") is False
        )

        stats = {
            "run": run + 1,
            "runtime_seconds": round(
                time.perf_counter() - start, 2
            ),
            "search_calls": result["search_calls"],
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "cache_size": len(shared_cache),
            "datasets_found": len(result["datasets"])
        }

        print(json.dumps(stats, indent=2))

        results.append({
            "stats": stats,
            "discovery": result
        })

    output = Path(
        "reports_v4/dataset_cache_test.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output.write_text(
        json.dumps(
            {
                "runs": results,
                "metrics": callback.summary()
            },
            indent=2,
            ensure_ascii=False
        )
    )

    print("\nSaved to:", output)


if __name__ == "__main__":

    asyncio.run(main())