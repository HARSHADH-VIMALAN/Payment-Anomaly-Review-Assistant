import pandas as pd
def apply_payment_component(data, weight):
    """
    Apply the selected second signal to payment priority.
    Required columns:
    event_id, chronological_block, neural_score, linear_score
    Formula:
    component_score = neural_score + weight * linear_score
    """
    required = [
        "event_id",
        "chronological_block",
        "neural_score",
        "linear_score"
    ]
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    result = data.copy()
    result["baseline_contribution"] = (
        result["linear_score"] * weight
    )
    result["component_score"] = (
        result["neural_score"]
        + result["baseline_contribution"]
    )
    result = result.sort_values(
        ["chronological_block", "component_score", "event_id"],
        ascending=[True, False, True],
        kind="mergesort"
    ).copy()
    result["component_rank"] = (
        result.groupby("chronological_block")
        ["component_score"]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    return result
