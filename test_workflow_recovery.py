
import asyncio

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from test_paper_recovery import TestEngine


class RecoveryState(TypedDict, total=False):

    profile: dict
    papers: list[dict]
    evidence: list[dict]
    screening: list[dict]
    completed: bool


async def main():

    calls = {
        "retrieve": 0,
        "extract": 0,
        "finish": 0
    }

    papers = [
        {
            "pmid": str(i),
            "title": f"Paper {i}",
            "abstract": "Example scientific abstract.",
            "publication_types": []
        }
        for i in range(1, 4)
    ]

    profile = {
        "topic": "MRONJ prediction"
    }

    with TemporaryDirectory() as directory:

        directory = Path(directory)

        graph_db = str(
            directory / "graph.sqlite"
        )

        paper_db = (
            directory / "papers.sqlite"
        )

        config = {
            "configurable": {
                "thread_id": "combined-recovery-test"
            }
        }

        def build_graph(engine, saver):

            async def retrieve(state):

                calls["retrieve"] += 1

                print("Running retrieve node")

                return {
                    "papers": papers
                }

            async def extract(state):

                calls["extract"] += 1

                print("Running extract node")

                return await engine.extract(state)

            async def finish(state):

                calls["finish"] += 1

                print("Running finish node")

                return {
                    "completed": True
                }

            builder = StateGraph(RecoveryState)

            builder.add_node("retrieve", retrieve)
            builder.add_node("extract", extract)
            builder.add_node("finish", finish)

            builder.add_edge(START, "retrieve")
            builder.add_edge("retrieve", "extract")
            builder.add_edge("extract", "finish")
            builder.add_edge("finish", END)

            return builder.compile(
                checkpointer=saver
            )

        # FIRST EXECUTION

        print("\n===== FIRST EXECUTION =====")

        first_engine = TestEngine(
            paper_db,
            fail_on="Paper 3"
        )

        async with AsyncSqliteSaver.from_conn_string(
            graph_db
        ) as saver:

            graph = build_graph(
                first_engine,
                saver
            )

            try:

                await graph.ainvoke(
                    {"profile": profile},
                    config=config
                )

            except RuntimeError as error:

                assert str(error) == (
                    "Simulated API connection failure"
                )

                print("Expected failure:", error)

            else:

                raise AssertionError(
                    "Expected failure did not occur"
                )

            snapshot = await graph.aget_state(
                config
            )

            assert snapshot.next == ("extract",)

            assert len(
                snapshot.values["papers"]
            ) == 3

            assert calls["retrieve"] == 1
            assert calls["finish"] == 0

            print(
                "Graph checkpoint preserved: PASSED"
            )

            for paper in papers[:2]:

                key = first_engine.paper_store.make_key(
                    paper,
                    profile,
                    "mock-test-model"
                )

                assert (
                    first_engine.paper_store.load(key)
                    is not None
                )

            print(
                "Paper checkpoints preserved: PASSED"
            )

        # SECOND EXECUTION

        print("\n===== RESUMED EXECUTION =====")

        second_engine = TestEngine(
            paper_db
        )

        async with AsyncSqliteSaver.from_conn_string(
            graph_db
        ) as saver:

            graph = build_graph(
                second_engine,
                saver
            )

            result = await graph.ainvoke(
                None,
                config=config
            )

            snapshot = await graph.aget_state(
                config
            )

            assert snapshot.next == ()

        assert calls["retrieve"] == 1
        assert calls["extract"] == 2
        assert calls["finish"] == 1

        assert second_engine.processed == [
            "Paper 3"
        ]

        assert second_engine.mock_calls == 2

        assert result["completed"] is True

        assert len(result["screening"]) == 3
        assert len(result["evidence"]) == 2

        print("\nGraph node calls:", calls)

        print(
            "Resumed LLM calls:",
            second_engine.mock_calls
        )

        print(
            "Completed workflow nodes skipped: PASSED"
        )

        print(
            "Completed papers skipped: PASSED"
        )

        print(
            "Final state reconstructed: PASSED"
        )

        print(
            "\nAll combined workflow recovery tests passed."
        )


if __name__ == "__main__":

    asyncio.run(main())
