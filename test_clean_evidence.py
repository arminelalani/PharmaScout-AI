
import json

from pathlib import Path
from copy import deepcopy

from pharmascout import Engine


path = Path(
    "reports_v4/evidence_optimization_test.json"
)

report = json.loads(
    path.read_text(encoding="utf-8")
)

rows = report["evidence"]

assert rows, "No evidence available"

engine = Engine(None)

original_snapshot = deepcopy(rows)

original = [
    {
        "pmid": row["pmid"],
        "title": row["title"],
        "relevance": row["relevance"],
        "fields": row["fields"]
    }
    for row in rows
]

compact = engine.clean_evidence(rows)

assert len(compact) == len(rows)

print("Paper preservation: PASSED")

total_fields = 0
original_quotes = 0
unique_quotes = 0

for source, optimized in zip(rows, compact):

    assert source["pmid"] == optimized["pmid"]
    assert source["title"] == optimized["title"]
    assert source["relevance"] == optimized["relevance"]

    assert set(source["fields"]) == set(
        optimized["fields"]
    )

    bank = optimized["quote_bank"]

    unique_quotes += len(bank)

    for field, item in source["fields"].items():

        total_fields += 1

        new_item = optimized["fields"][field]

        assert new_item["value"] == item["value"]

        assert new_item["status"] == item["status"]

        quotes = item.get("quotes", [])

        original_quotes += len(quotes)

        reconstructed = [
            bank[qid]
            for qid in new_item["quote_ids"]
        ]

        assert reconstructed == list(
            dict.fromkeys(quotes)
        )

print("All field values preserved: PASSED")
print("All field statuses preserved: PASSED")
print("All supporting quotes recoverable: PASSED")

assert rows == original_snapshot

print("Original evidence unchanged: PASSED")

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

print("\n===== RESULTS =====")

print("Papers:", len(rows))
print("Evidence fields:", total_fields)
print("Original quote occurrences:", original_quotes)
print("Unique quotes per paper:", unique_quotes)
print("Original characters:", original_size)
print("Optimized characters:", compact_size)
print(f"Context reduction: {reduction:.2f}%")

print("\nAll clean evidence tests passed.")
