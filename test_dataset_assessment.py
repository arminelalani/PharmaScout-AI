import asyncio
import json
import os
import time

from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from dataset_agent import (
    assess_datasets,
    validate_dataset_assessments
)


async def main():

    load_dotenv()

    model = ChatOpenAI(
        model=os.getenv(
            "OPENAI_MODEL",
            "gpt-4.1-mini"
        ),
        temperature=0.2,
        timeout=180,
        max_retries=2
    )

    report = json.loads(
        Path(
            "reports_v3/dataset_agent_v3_test.json"
        ).read_text(encoding="utf-8")
    )

    requirements = report["requirements"]
    datasets = report["datasets"]

    print("Datasets loaded:", len(datasets))

    start = time.perf_counter()

    result = await assess_datasets(
        model,
        requirements,
        datasets
    )

    validated = validate_dataset_assessments(
        requirements,
        datasets,
        result["assessments"]
    )

    output = {
        "requirements": requirements,
        "datasets": datasets,
        "raw_assessments": result["assessments"],
        "assessments": validated["assessments"],
        "validation_audit":
            validated["validation_audit"],
        "unassessed_record_ids":
            validated["unassessed_record_ids"],
        "errors": result["errors"],
        "metrics": {
            "datasets_loaded": len(datasets),
            "datasets_assessed": len(
                validated["assessments"]
            ),
            "runtime_seconds": round(
                time.perf_counter() - start, 2
            )
        }
    }

    path = Path(
        "reports_v3/dataset_assessment_test.json"
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_text(
        json.dumps(
            output,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\nAssessment results:")

    for item in validated["assessments"]:

        print(
            item["record_id"],
            item["relevance"],
            item["access_status"],
            item["suitability"],
            sep=" | "
        )

    print("\nMetrics:", output["metrics"])
    print("\nSaved to:", path)


if __name__ == "__main__":
    asyncio.run(main())