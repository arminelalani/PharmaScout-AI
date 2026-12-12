
from pathlib import Path
from tempfile import TemporaryDirectory

from metrics_store import MetricsStore


with TemporaryDirectory() as directory:

    db_path = Path(directory) / "metrics.sqlite"

    store = MetricsStore(db_path)

    thread_id = "runtime-test"

    assert store.runtime_summary(thread_id) == {
        "execution_attempts": 0,
        "cumulative_runtime_seconds": 0
    }

    print("Empty runtime: PASSED")

    store.record_runtime(
        thread_id,
        "attempt-001",
        120.5
    )

    print("First runtime saved: PASSED")

    resumed = MetricsStore(db_path)

    resumed.record_runtime(
        thread_id,
        "attempt-002",
        80.3
    )

    result = resumed.runtime_summary(thread_id)

    assert result["execution_attempts"] == 2

    assert result["cumulative_runtime_seconds"] == 200.8

    print("Cumulative runtime: PASSED")

    resumed.record_runtime(
        thread_id,
        "attempt-002",
        80.3
    )

    assert resumed.runtime_summary(thread_id) == result

    print("Duplicate protection: PASSED")

    resumed.record_runtime(
        thread_id,
        "attempt-002",
        90.3
    )

    result = resumed.runtime_summary(thread_id)

    assert result["execution_attempts"] == 2

    assert result["cumulative_runtime_seconds"] == 210.8

    print("Runtime update: PASSED")

    resumed.record_runtime(
        "another-thread",
        "attempt-001",
        50
    )

    assert resumed.runtime_summary(thread_id) == result

    print("Thread isolation: PASSED")

    print("\nFinal runtime metrics:")
    print(result)

    print("\nAll runtime tests passed.")
