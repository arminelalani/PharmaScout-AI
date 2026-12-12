import asyncio
import json

from types import SimpleNamespace

from dataset_agent import cached_dataset_search


class FakeSession:

    def __init__(self):

        self.calls = 0

    async def call_tool(
        self,
        name,
        arguments
    ):

        self.calls += 1

        return SimpleNamespace(
            isError=False,
            content=[
                SimpleNamespace(
                    text=json.dumps({
                        "datasets": [
                            {"record_id": "test_001"}
                        ],
                        "total_matches": 1,
                        "returned": 1
                    })
                )
            ]
        )


async def main():

    session = FakeSession()

    shared_cache = {}

    query = (
        'MRONJ OR '
        '"medication-related osteonecrosis of the jaw"'
    )

    data1, hit1 = await cached_dataset_search(
        session,
        query,
        5,
        shared_cache
    )

    assert hit1 is False
    assert session.calls == 1

    print("First search: CACHE MISS - PASSED")

    data2, hit2 = await cached_dataset_search(
        session,
        query,
        5,
        shared_cache
    )

    assert hit2 is True
    assert session.calls == 1
    assert data1 == data2

    print("Repeated search: CACHE HIT - PASSED")

    data3, hit3 = await cached_dataset_search(
        session,
        query,
        10,
        shared_cache
    )

    assert hit3 is False
    assert session.calls == 2

    print("Different limit: CACHE MISS - PASSED")

    print("\nTotal search requests: 3")
    print("Actual MCP calls:", session.calls)
    print("Cache entries:", len(shared_cache))

    print("\nAll deterministic cache tests passed.")


if __name__ == "__main__":

    asyncio.run(main())