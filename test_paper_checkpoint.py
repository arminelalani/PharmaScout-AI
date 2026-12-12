from pathlib import Path
from tempfile import TemporaryDirectory

from checkpoint_store import PaperCheckpointStore


with TemporaryDirectory() as directory:

    db = Path(directory) / "test.sqlite"

    store = PaperCheckpointStore(db)

    paper = {
        "pmid": "12345",
        "title": "Example study",
        "abstract": "Example scientific abstract."
    }

    profile = {
        "topic": "MRONJ prediction"
    }

    key = store.make_key(
        paper,
        profile,
        model_id="test-model"
    )

    assert store.load(key) is None

    print("Initial cache miss: PASSED")

    payload = {
        "screening": {
            "relevance": "direct"
        },
        "evidence": {
            "sample_size": 340
        }
    }

    store.save(key, payload)

    # Reopen persistent storage

    new_store = PaperCheckpointStore(db)

    recovered = new_store.load(key)

    assert recovered == payload

    print("Persistent recovery: PASSED")

    new_key = new_store.make_key(
        paper,
        {"topic": "Drug toxicity prediction"},
        model_id="test-model"
    )

    assert new_key != key
    assert new_store.load(new_key) is None

    print("Different research topic: PASSED")

    new_model_key = new_store.make_key(
        paper,
        profile,
        model_id="another-model"
    )

    assert new_store.load(new_model_key) is None

    print("Different model: PASSED")

    print("\nAll paper checkpoint tests passed.")