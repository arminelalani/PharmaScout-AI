import asyncio

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


class TestState(TypedDict):
    value: int


async def main():

    calls = {
        "first": 0,
        "second": 0
    }

    should_fail = True

    async def first_node(state):

        calls["first"] += 1

        print("Running first node")

        return {
            "value": state["value"] + 10
        }

    async def second_node(state):

        calls["second"] += 1

        print("Running second node")

        if should_fail:

            raise RuntimeError(
                "Simulated connection failure"
            )

        return {
            "value": state["value"] + 20
        }

    builder = StateGraph(TestState)

    builder.add_node("first", first_node)
    builder.add_node("second", second_node)

    builder.add_edge(START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", END)

    config = {
        "configurable": {
            "thread_id": "checkpoint-test-001"
        }
    }

    with TemporaryDirectory() as directory:

        db_path = str(
            Path(directory) / "test.sqlite"
        )

        # First execution

        async with AsyncSqliteSaver.from_conn_string(
            db_path
        ) as saver:

            graph = builder.compile(
                checkpointer=saver
            )

            try:

                await graph.ainvoke(
                    {"value": 0},
                    config=config
                )

            except RuntimeError as error:

                print("\nExpected failure:", error)

            snapshot = await graph.aget_state(
                config
            )

            print("Saved state:", snapshot.values)
            print("Next node:", snapshot.next)

            assert snapshot.values["value"] == 10
            assert snapshot.next == ("second",)

        # Reopen database and resume

        should_fail = False

        async with AsyncSqliteSaver.from_conn_string(
            db_path
        ) as saver:

            graph = builder.compile(
                checkpointer=saver
            )

            result = await graph.ainvoke(
                None,
                config=config
            )

        print("\nFinal result:", result)
        print("Node calls:", calls)

        assert result["value"] == 30
        assert calls["first"] == 1
        assert calls["second"] == 2

        print("\nCheckpoint resume: PASSED")


if __name__ == "__main__":

    asyncio.run(main())
    