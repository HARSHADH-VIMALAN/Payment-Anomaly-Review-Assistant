import pandas as pd
import numpy as np
def _missing_is_empty(value):
    if value is None:
        return True
    if isinstance(value, (list, tuple, set)):
        return len(value) == 0
    if isinstance(value, str):
        return value.strip() in (
            "",
            "[]",
            "None",
            "nan"
        )
    try:
        return bool(pd.isna(value))
    except Exception:
        return False
def _as_bool(value):
    if isinstance(value, str):
        return value.strip().lower() in (
            "true",
            "1",
            "yes"
        )
    return bool(value)
def apply_policy_gate(frame):
    result = frame.copy()
    eligible_values = []
    reasons = []
    for _, row in result.iterrows():
        status = str(row.get("status", ""))
        policy_status = str(
            row.get("policy_status", "")
        )
        policy_id = str(
            row.get("policy_id", "")
        )
        scoring = str(
            row.get("model_scoring", "")
        )
        base_eligible = _as_bool(
            row.get("queue_eligible", False)
        )
        evidence_complete = _missing_is_empty(
            row.get("missing_evidence_event_ids", [])
        )
        score = pd.to_numeric(
            pd.Series([
                row.get("component_score")
            ]),
            errors="coerce"
        ).iloc[0]
        if (
            status == "insufficient_history"
            or policy_status == "insufficient_history"
        ):
            eligible = False
            reason = "held_insufficient_history"
        elif (
            status == "evidence_incomplete"
            or policy_status == "evidence_incomplete"
            or not evidence_complete
        ):
            eligible = False
            reason = "held_for_manual_evidence_review"
        elif (
            policy_id == "POL-04"
            or policy_status == "routine"
        ):
            eligible = False
            reason = "excluded_routine_policy_POL04"
        elif (
            status == "ok"
            and scoring == "completed"
            and policy_id == "POL-01"
            and policy_status == "review"
            and base_eligible
            and evidence_complete
            and pd.notna(score)
        ):
            eligible = True
            reason = (
                "eligible_policy_review_with_complete_evidence"
            )
        else:
            eligible = False
            reason = "not_eligible_under_policy_gate"
        eligible_values.append(eligible)
        reasons.append(reason)
    result["policy_eligible"] = eligible_values
    result["policy_eligibility_reason"] = reasons
    return result
def rank_eligible_queues(frame, min_queue_size=10):
    result = apply_policy_gate(frame)
    result["policy_component_rank"] = np.nan
    result["policy_review_queue_position"] = np.nan
    result["policy_selected_for_review"] = False
    result["policy_ranking_status"] = "not_eligible"
    for block, group in result.groupby(
        "chronological_block",
        dropna=False
    ):
        eligible_indices = group.index[
            group["policy_eligible"]
        ]
        if len(eligible_indices) == 0:
            continue
        if len(eligible_indices) < min_queue_size:
            result.loc[
                eligible_indices,
                "policy_ranking_status"
            ] = "not_ranked_queue_below_minimum_10"
            continue
        ordered = result.loc[
            eligible_indices
        ].sort_values(
            [
                "component_score",
                "event_id"
            ],
            ascending=[
                False,
                True
            ],
            kind="mergesort"
        )
        for rank, row_index in enumerate(
            ordered.index,
            start=1
        ):
            result.loc[
                row_index,
                "policy_component_rank"
            ] = rank
            result.loc[
                row_index,
                "policy_ranking_status"
            ] = "ranked_queue"
            if rank <= 10:
                result.loc[
                    row_index,
                    "policy_review_queue_position"
                ] = rank
                result.loc[
                    row_index,
                    "policy_selected_for_review"
                ] = True
    return result
