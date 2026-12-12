import asyncio
import json
import os
import sys

from pathlib import Path

from dotenv import load_dotenv

from langchain_openai import ChatOpenAI

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from pharmascout import Engine, MetricsCallback


async def main():

    load_dotenv()

    profile = json.loads(
        Path("profile.json").read_text()
    )

    callback = MetricsCallback()

    model = ChatOpenAI(
        model=os.getenv(
            "OPENAI_MODEL",
            "gpt-4.1-mini"
        ),
        temperature=0.2,
        timeout=120,
        max_retries=2,
        callbacks=[callback]
    )

    server = StdioServerParameters(
        command=sys.executable,
        args=[
            str(
                Path(__file__).resolve().parent
                / "pubmed_server.py"
            )
        ]
    )

    async with stdio_client(server) as (read, write):

        async with ClientSession(read, write) as session:

            await session.initialize()

            engine = Engine(model, session)

            result = await engine.literature_agent(
                profile
            )

            result["search_trace"] = engine.trace

            result["metrics"] = callback.summary()

    print("\nSearch calls:", result["search_calls"])

    print("Agent rounds:", result["agent_rounds"])

    print("Unique papers:", result["unique_papers"])

    print(
        "Coverage target met:",
        result["coverage_target_met"]
    )

    print("\nRetrieved papers:")

    for paper in result["papers"]:

        print(
            paper["pmid"],
            "|",
            paper["title"]
        )

    output = Path(
        "reports_v4/literature_optimization_test.json"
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

    print("\nSaved to:", output)


if __name__ == "__main__":

    asyncio.run(main())
    