
import asyncio
import os

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pharmascout import Engine, run
from metrics_store import MetricsStore


async def main():

    calls = {
        "scientist": 0,
        "planner": 0,
        "validate": 0
    }

    async def scientist(self, state):

        calls["scientist"] += 1

        print("Running scientist")

        return {}

    async def planner(self, state):

        calls["planner"] += 1

        print("Running planner")

        await asyncio.sleep(0.1)

        if calls["planner"] == 1:

            raise RuntimeError(
                "Simulated planner failure"
            )

        return {}

    async def validate(self, state):

        calls["validate"] += 1

        print("Running validate")

        return {}

    profile = {
        "topic": "MRONJ prediction"
    }

    thread_id = "final-recovery-test"

    original_directory = Path.cwd()

    with TemporaryDirectory() as directory:

        os.chdir(directory)

        try:

            with (
                patch.object(
                    Engine, "scientist", scientist
                ),
                patch.object(
                    Engine, "planner", planner
                ),
                patch.object(
                    Engine, "validate", validate
                )
            ):

                print("\n===== FIRST EXECUTION =====")

                try:

                    await run(
                        profile=profile,
                        mode="llm",
                        model=None,
                        thread_id=thread_id
                    )

                except RuntimeError as error:

                    assert str(error) == (
                        "Simulated planner failure"
                    )

                    print("Expected failure:", error)

                else:

                    raise AssertionError(
                        "Expected failure did not occur"
                    )

                store = MetricsStore(
                    Path("checkpoints") / "metrics.sqlite"
                )

                first = store.runtime_summary(
                    thread_id
                )

                assert first["execution_attempts"] == 1

                assert first[
                    "cumulative_runtime_seconds"
                ] > 0

                print(
                    "Failed attempt runtime saved: PASSED"
                )

                print("\n===== RESUMED EXECUTION =====")

                result = await run(
                    profile=profile,
                    mode="llm",
                    model=None,
                    thread_id=thread_id,
                    resume=True
                )

                assert calls["scientist"] == 1
                assert calls["planner"] == 2
                assert calls["validate"] == 1

                print("Graph recovery: PASSED")

                cumulative = result[
                    "cumulative_metrics"
                ]

                assert cumulative[
                    "execution_attempts"
                ] == 2

                assert cumulative[
                    "cumulative_runtime_seconds"
                ] > first[
                    "cumulative_runtime_seconds"
                ]

                assert cumulative["llm_calls"] == 0

                print("Cumulative runtime: PASSED")

                assert result["checkpoint"][
                    "resumed"
                ] is True

                print("Resume metadata: PASSED")

                print("\nNode calls:", calls)

                print("\nCumulative metrics:")
                print(cumulative)

                print(
                    "\nAll final run recovery tests passed."
                )

        finally:

            os.chdir(original_directory)


if __name__ == "__main__":

    asyncio.run(main())
