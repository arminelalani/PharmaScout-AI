
import json

from pharmascout import Engine


engine = Engine(None)

quote = (
    "We conducted a retrospective chart "
    "review of 340 patients who received "
    "antiresorptive therapy."
)

candidates = {
    "sample_size": {
        "field": "sample_size",
        "value": "340 patients",
        "quotes": [quote],
        "sentence_ids": ["S1"],
        "status": "reported"
    },
    "study_design": {
        "field": "study_design",
        "value": "Retrospective chart review",
        "quotes": [quote],
        "sentence_ids": ["S1"],
        "status": "reported"
    },
    "population": {
        "field": "population",
        "value": "Patients receiving antiresorptive therapy",
        "quotes": [quote],
        "sentence_ids": ["S1"],
        "status": "reported"
    }
}

original = {
    "candidates": candidates
}

compact = engine.compact_verification_context(
    candidates
)

assert len(compact["quote_bank"]) == 1

print("Quote deduplication: PASSED")

assert set(compact["candidates"]) == set(candidates)

print("Field preservation: PASSED")

for field, item in candidates.items():

    compressed = compact["candidates"][field]

    assert compressed["value"] == item["value"]

    reconstructed = [
        compact["quote_bank"][qid]
        for qid in compressed["quote_ids"]
    ]

    assert reconstructed == item["quotes"]

print("Scientific evidence preservation: PASSED")

original_size = len(
    json.dumps(original, ensure_ascii=False)
)

compact_size = len(
    json.dumps(compact, ensure_ascii=False)
)

reduction = (
    1 - compact_size / original_size
) * 100

assert compact_size < original_size

print("Context size reduction: PASSED")

print("\nOriginal characters:", original_size)

print("Optimized characters:", compact_size)

print(f"Reduction: {reduction:.2f}%")

print("\nAll context optimization tests passed.")
