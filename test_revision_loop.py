from pharmascout import Engine

engine = Engine(None)

cases = [
    ("within_assumed_budget", False, 0, "finalize"),
    ("over_budget", False, 0, "revise_proposal"),
    ("within_assumed_budget", True, 0, "revise_proposal"),
    ("over_budget", True, 1, "revise_proposal"),
    ("over_budget", True, 2, "finalize"),
    ("unknown", False, 0, "finalize")
]

for budget, timeline, rounds, expected in cases:

    state = {
        "validation": {
            "budget_status": budget,
            "timeline_over_limit": timeline,
            "claim_audit": []
        },
        "revision_rounds": rounds
    }

    result = engine.route_after_validation(state)

    assert result == expected

    print(
        budget,
        timeline,
        rounds,
        "->",
        result,
        "| PASSED"
    )

print("\nAll revision routing tests passed.")