
import asyncio

from pathlib import Path
from tempfile import TemporaryDirectory

from pharmascout import (
    Engine,
    FIELDS,
    RelevanceScreening,
    SentenceExtraction
)

from checkpoint_store import PaperCheckpointStore


class MockModel:

    model_name = "mock-test-model"


class TestEngine(Engine):

    def __init__(self, db_path, fail_on=None):

        super().__init__(MockModel())

        self.paper_store = PaperCheckpointStore(
            db_path
        )

        self.fail_on = fail_on

        self.processed = []

        self.mock_calls = 0

    async def ask(self, schema, instructions, data):

        self.mock_calls += 1

        if schema is RelevanceScreening:

            title = data["title"]

            self.processed.append(title)

            if title == self.fail_on:

                raise RuntimeError(
                    "Simulated API connection failure"
                )

            return {
                "relevance": (
                    "irrelevant"
                    if title == "Paper 2"
                    else "direct"
                ),
                "reason": "Mock screening result",
                "matched_elements": [],
                "mismatched_elements": []
            }

        if schema is SentenceExtraction:

            return {
                "evidence": [
                    {
                        "field": field,
                        "value": "not_reported",
                        "sentence_ids": [],
                        "status": "not_reported"
                    }
                    for field in data["fields"]
                ]
            }

        raise AssertionError(
            f"Unexpected schema: {schema}"
        )


async def main():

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

        db_path = (
            Path(directory) / "papers.sqlite"
        )

        print("\n===== FIRST EXECUTION =====")

        first = TestEngine(
            db_path,
            fail_on="Paper 3"
        )

        try:

            await first.screen_extract(
                papers,
                profile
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

        for paper in papers[:2]:

            key = first.paper_store.make_key(
                paper,
                profile,
                "mock-test-model"
            )

            assert first.paper_store.load(key) is not None

        third_key = first.paper_store.make_key(
            papers[2],
            profile,
            "mock-test-model"
        )

        assert first.paper_store.load(third_key) is None

        print("Completed papers persisted: PASSED")

        print("\n===== SECOND EXECUTION =====")

        second = TestEngine(db_path)

        rows, screening = await second.screen_extract(
            papers,
            profile
        )

        assert second.processed == ["Paper 3"]

        assert len(screening) == 3

        assert len(rows) == 2

        assert [r["pmid"] for r in rows] == ["1", "3"]

        assert all(
            set(row["fields"]) == set(FIELDS)
            for row in rows
        )

        assert second.mock_calls == 2

        print("Previously completed papers skipped: PASSED")

        print("Irrelevant paper recovered: PASSED")

        print("Evidence reconstruction: PASSED")

        print("Only unfinished paper processed: PASSED")

        print("\n===== THIRD EXECUTION =====")

        third = TestEngine(db_path)

        cached_rows, cached_screening = (
            await third.screen_extract(
                papers,
                profile
            )
        )

        assert third.mock_calls == 0

        assert cached_rows == rows

        assert cached_screening == screening

        print("Full cache recovery: PASSED")

        print("Mock LLM calls:", third.mock_calls)

        print("\nAll paper recovery tests passed.")


if __name__ == "__main__":

    asyncio.run(main())
