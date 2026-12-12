
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from langchain_core.messages import AIMessage
from langchain_core.outputs import (
    LLMResult,
    ChatGeneration
)

from pharmascout import MetricsCallback
from metrics_store import MetricsStore


def make_response(input_tokens, output_tokens):

    return LLMResult(
        generations=[
            [
                ChatGeneration(
                    message=AIMessage(
                        content="Mock scientific response",
                        usage_metadata={
                            "input_tokens": input_tokens,
                            "output_tokens": output_tokens,
                            "total_tokens": (
                                input_tokens + output_tokens
                            )
                        },
                        response_metadata={
                            "model_name": "mock-model"
                        }
                    )
                )
            ]
        ]
    )


def main():

    with TemporaryDirectory() as directory:

        db_path = (
            Path(directory) / "metrics.sqlite"
        )

        thread_id = "callback-test-001"

        store = MetricsStore(db_path)

        print("\n===== FIRST EXECUTION =====")

        callback = MetricsCallback(
            store=store,
            thread_id=thread_id
        )

        callback.on_llm_end(
            make_response(1000, 200),
            run_id=uuid4()
        )

        callback.on_llm_end(
            make_response(1500, 300),
            run_id=uuid4()
        )

        callback.on_llm_error(
            RuntimeError("Simulated API failure"),
            run_id=uuid4()
        )

        first = callback.cumulative_summary()

        assert first["llm_calls"] == 3
        assert first["completed_calls"] == 2
        assert first["failed_calls"] == 1
        assert first["total_tokens"] == 3000
        assert first["calls_missing_usage"] == 1

        print("Callback event persistence: PASSED")

        print("\n===== RESUMED EXECUTION =====")

        new_store = MetricsStore(db_path)

        resumed = MetricsCallback(
            store=new_store,
            thread_id=thread_id
        )

        assert resumed.cumulative_summary() == first

        print("Previous metrics recovered: PASSED")

        assert resumed.summary()["llm_calls"] == 0

        resumed.on_llm_end(
            make_response(2000, 400),
            run_id=uuid4()
        )

        current = resumed.summary()

        cumulative = resumed.cumulative_summary()

        assert current["llm_calls"] == 1
        assert current["total_tokens"] == 2400

        assert cumulative["llm_calls"] == 4
        assert cumulative["completed_calls"] == 3
        assert cumulative["failed_calls"] == 1
        assert cumulative["total_tokens"] == 5400

        print("Current attempt metrics: PASSED")
        print("Cumulative callback metrics: PASSED")

        independent = MetricsCallback(
            store=new_store,
            thread_id="independent-thread"
        )

        assert (
            independent.cumulative_summary()["llm_calls"]
            == 0
        )

        print("Independent thread isolation: PASSED")

        print("\nCurrent execution metrics:")
        print(current)

        print("\nCumulative metrics:")
        print(cumulative)

        print("\nAll metrics callback tests passed.")


if __name__ == "__main__":

    main()
