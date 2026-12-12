
from pathlib import Path
from tempfile import TemporaryDirectory

from metrics_store import MetricsStore


with TemporaryDirectory() as directory:

    db_path = Path(directory) / "metrics.sqlite"

    store = MetricsStore(db_path)

    thread_id = "research-001"

    # FIRST EXECUTION

    store.record(
        thread_id=thread_id,
        event_id="call-001",
        model_id="test-model",
        status="completed",
        input_tokens=1000,
        output_tokens=200
    )

    store.record(
        thread_id=thread_id,
        event_id="call-002",
        model_id="test-model",
        status="completed",
        input_tokens=1500,
        output_tokens=300
    )

    store.record(
        thread_id=thread_id,
        event_id="call-003",
        model_id="test-model",
        status="failed",
        missing_usage=True
    )

    first = store.summary(thread_id)

    assert first["llm_calls"] == 3
    assert first["completed_calls"] == 2
    assert first["failed_calls"] == 1
    assert first["total_tokens"] == 3000

    print("First execution metrics: PASSED")

    # REOPEN DATABASE

    resumed = MetricsStore(db_path)

    assert resumed.summary(thread_id) == first

    print("Persistent metrics recovery: PASSED")

    # SECOND EXECUTION

    resumed.record(
        thread_id=thread_id,
        event_id="call-004",
        model_id="test-model",
        status="completed",
        input_tokens=2000,
        output_tokens=400
    )

    combined = resumed.summary(thread_id)

    assert combined["llm_calls"] == 4
    assert combined["completed_calls"] == 3
    assert combined["failed_calls"] == 1
    assert combined["input_tokens"] == 4500
    assert combined["output_tokens"] == 900
    assert combined["total_tokens"] == 5400
    assert combined["calls_missing_usage"] == 1

    print("Cumulative metrics: PASSED")

    # DUPLICATE EVENT

    resumed.record(
        thread_id=thread_id,
        event_id="call-004",
        model_id="test-model",
        status="completed",
        input_tokens=2000,
        output_tokens=400
    )

    assert resumed.summary(thread_id) == combined

    print("Duplicate event protection: PASSED")

    # INDEPENDENT RESEARCH THREAD

    resumed.record(
        thread_id="research-002",
        event_id="call-001",
        model_id="test-model",
        status="completed",
        input_tokens=100,
        output_tokens=50
    )

    assert resumed.summary(
        "research-002"
    )["total_tokens"] == 150

    assert resumed.summary(thread_id) == combined

    print("Thread isolation: PASSED")

    assert resumed.summary(
        "unknown-thread"
    )["llm_calls"] == 0

    print("Empty thread: PASSED")

    print("\nFinal cumulative metrics:")

    for key, value in combined.items():
        print(f"{key}: {value}")

    print("\nAll persistent metrics tests passed.")
