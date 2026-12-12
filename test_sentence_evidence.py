from pharmascout import Engine

engine = Engine(None)

abstract = (
    "Gradient boosting achieved an AUC of 0.8283. "
    "Validation with the test dataset yielded "
    "an AUC of 0.7526."
)

sentence_map = engine.split_sentences(abstract)

print("Sentence map:", sentence_map)

items = [
    {
        "field": "performance_metrics",
        "value": "AUC 0.8283; test AUC 0.7526",
        "sentence_ids": ["S1", "S2"],
        "status": "reported"
    }
]

result = engine.resolve_sentence_evidence(
    items,
    sentence_map
)

assert len(sentence_map) == 2
assert len(result[0]["quotes"]) == 2

assert all(
    quote in abstract
    for quote in result[0]["quotes"]
)

print("Valid sentence IDs: PASSED")

items[0]["sentence_ids"] = ["S99"]

result = engine.resolve_sentence_evidence(
    items,
    sentence_map
)

assert result[0]["quotes"] == []
assert "resolution_error" in result[0]

print("Invalid sentence IDs: PASSED")

print("All sentence evidence tests passed.")