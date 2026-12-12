from pharmascout import Engine


engine = Engine(None)


for dataset_status, expected in [
    (
        "no_suitable_candidate_identified",
        "blocked"
    ),
    (
        "promising_metadata",
        "conditional"
    ),
    (
        "conditional_metadata",
        "conditional"
    ),
    (
        "search_failed",
        "insufficient_information"
    ),
    (
        "search_incomplete",
        "insufficient_information"
    )
]:

    state = {
        "feasibility": {
            "status": "feasible_under_assumptions",
            "blockers": [],
            "assumptions": [],
            "recommended_idea": "Test idea",
            "fallback": ""
        },
        "dataset_status": {
            "ideas": [
                {
                    "idea_id": "idea_1",
                    "status": dataset_status
                }
            ]
        }
    }

    result = engine.feasibility_gate(state)

    gate = result["feasibility_gate"]

    assert gate["status"] == expected

    assert gate["ready_to_execute"] is False

    print(
        dataset_status,
        "->",
        gate["status"],
        "|",
        gate["validated_status"],
        "| PASSED"
    )


print("\nAll feasibility gate tests passed.")