import asyncio
import json
import sys

from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():

    server_path = Path(__file__).resolve().parent / "dataset_server.py"

    server = StdioServerParameters(
        command=sys.executable,
        args=[str(server_path)]
    )

    async with stdio_client(server) as (read, write):

        async with ClientSession(read, write) as session:

            await session.initialize()

            tools = await session.list_tools()

            print(
                "Available tools:",
                [t.name for t in tools.tools]
            )

            for query in [
                "MRONJ OR osteonecrosis",
                "drug toxicity"
            ]:

                result = await session.call_tool(
                    "search_datasets",
                    arguments={
                        "query": query,
                        "limit": 5
                    }
                )

                if result.isError:
                    print("Search failed:", result.content)
                    continue

                data = json.loads(
                    result.content[0].text
                )

                print("\nQuery:", query)
                print("Total matches:", data["total_matches"])
                print("Returned:", data["returned"])

                for dataset in data["datasets"]:

                    print(
                        dataset["record_id"],
                        dataset["title"],
                        dataset["access_right"],
                        sep=" | "
                    )


if __name__ == "__main__":
    asyncio.run(main())