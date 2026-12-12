import asyncio
import json
import os

from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from dataset_agent import discover_datasets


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

    requirements = {
        "topic": (
            "Machine learning prediction of MRONJ "
            "after tooth extraction"
        ),
        "prediction_unit": "patient",
        "outcome": "MRONJ occurrence after extraction",
        "required_features": [
            "antiresorptive medication exposure",
            "tooth extraction history",
            "clinical risk factors"
        ],
        "data_access": "public datasets only",
        "budget_usd": 500,
        "time_weeks": 12
    }

    result = await discover_datasets(
        model,
        requirements
    )

    output = Path(
    "reports_v3/dataset_agent_v3_test.json"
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
        ),
        encoding="utf-8"
    )

    print("\nSearch calls:", result["search_calls"])
    print("Unique datasets:", len(result["datasets"]))
    print("\nAgent summary:", result["summary"])
    print("\nSaved to:", output)


if __name__ == "__main__":
    asyncio.run(main())