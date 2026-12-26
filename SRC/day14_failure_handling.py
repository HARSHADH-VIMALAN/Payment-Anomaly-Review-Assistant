
import pandas as pd
import numpy as np
import payment_inference_pipeline as base
MIN_HISTORY = 3

def load_evidence_lookup():
    required = [
        "event_id",
        "event_evidence_id",
        "source_pointer",
        "account_id",
        "event_time"
    ]
    data = pd.read_csv(
        "Output/past_features.csv"
    )
    missing = [
        column
        for column in required
        if column not in data.columns
    ]
    if missing:
        raise ValueError(
            "past_features.csv is missing columns: "
            + str(missing)
        )
    data = data[required].copy()
    data["event_id"] = (
        data["event_id"].astype(str).str.strip()
    )
    data["event_evidence_id"] = (
        data["event_evidence_id"]
        .fillna("")
        .astype(str)
        .str.strip()
    )
    data["source_pointer"] = (
        data["source_pointer"]
        .fillna("")
        .astype(str)
        .str.strip()
    )
    if data["event_id"].duplicated().any():
        raise ValueError(
            "Duplicate event IDs in evidence lookup."
        )
    return data.set_index(
        "event_id",
        drop=False
    )

def policy_fields(resources, policy_id):
    policy_lookup = resources[3]
    policy = policy_lookup.get(
        policy_id,
        {}
    )
    return {
        "policy_id": policy_id,
        "policy_evidence_id": policy.get(
            "evidence_id",
            ""
        ),
        "policy_text": policy.get(
            "policy_text",
            ""
        ),
        "policy_source_pointer": policy.get(
            "source_pointer",
            ""
        )
    }

def current_event_evidence(event_id):
    return "PAY-" + str(event_id)

def infer_with_fallback(
    record,
    resources,
    evidence_lookup=None
):
    (
        ledger,
        past,
        past_lookup,
        policy_lookup,
        weight,
        baseline,
        neural
    ) = resources
    if evidence_lookup is None:
        evidence_lookup = load_evidence_lookup()
    event_id = str(
        record.get("event_id", "")
    ).strip()

    # STEP 1: Validate the input.
    check = base.validate_event(record)
    if check["status"] != "valid":
        result = dict(check)
        result.update({
            "fallback_action": "reject_input",
            "fallback_reason": check.get(
                "message",
                "Input validation failed."
            ),
            "model_scoring": "skipped",
            "queue_eligible": False,
            "affected_record_id": event_id
        })
        return result
    account_id = str(
        record["account_id"]
    ).strip()
    event_time = check["event_time_parsed"]
    amount = check["amount_parsed"]

    # STEP 2: Check duplicate event ID conflicts.
    collision = ledger[
        ledger["event_id"].astype(str) == event_id
    ]
    if len(collision):
        same = (
            str(collision.iloc[0]["account_id"])
            == account_id
            and
            pd.to_datetime(
                collision.iloc[0]["event_time"]
            ) == event_time
            and
            np.isclose(
                float(collision.iloc[0]["amount"]),
                amount
            )
        )
        if not same:
            return {
                "status": "invalid_input",
                "event_id": event_id,
                "missing_fields": [],
                "message": (
                    "event_id already exists with "
                    "different payment details."
                ),
                "fallback_action": "reject_input",
                "fallback_reason": (
                    "Duplicate event ID with conflicting details."
                ),
                "model_scoring": "skipped",
                "queue_eligible": False,
                "affected_record_id": event_id
            }

    # STEP 3: Build historical payment features.
    feature_input = {
        "event_time": event_time,
        "account_id": account_id,
        "amount": amount
    }
    features, prior_ids, recent_ids = (
        base.build_features(
            feature_input,
            ledger,
            past_lookup
        )
    )

    # STEP 4: Verify historical evidence.
    current_evidence_id = current_event_evidence(
        event_id
    )
    prior_evidence_ids = []
    missing_evidence_ids = []
    for prior_id in prior_ids:
        if prior_id not in evidence_lookup.index:
            missing_evidence_ids.append(prior_id)
            continue
        evidence_row = evidence_lookup.loc[
            prior_id
        ]
        evidence_id = str(
            evidence_row["event_evidence_id"]
        ).strip()
        source_pointer = str(
            evidence_row["source_pointer"]
        ).strip()
        if not evidence_id or not source_pointer:
            missing_evidence_ids.append(prior_id)
        else:
            prior_evidence_ids.append(
                evidence_id
            )

    # Build common output fields.
    if event_id in set(ledger["event_id"].astype(str)):
        current_source_pointer = (
            "Output/ledger.csv#event_id=" + event_id
        )
    else:
        current_source_pointer = (
            "input_record:event_id=" + event_id
        )
    base_fields = {
        "event_id": event_id,
        "account_id": account_id,
        "event_time": event_time.isoformat(),
        "chronological_block": (
            str(record.get(
                "chronological_block",
                "UNASSIGNED"
            ))
        ),
        "evaluation_block": (
            str(record.get(
                "evaluation_block",
                "UNASSIGNED"
            ))
        ),
        "amount": amount,
        "prior_account_event_count": int(
            features["prior_account_event_count"]
        ),
        "prior_event_count_10m": int(
            features["prior_event_count_10m"]
        ),
        "prior_median_amount": (
            None
            if pd.isna(features["prior_median_amount"])
            else float(features["prior_median_amount"])
        ),
        "amount_to_prior_median_ratio": (
            None
            if pd.isna(
                features["amount_to_prior_median_ratio"]
            )
            else float(
                features["amount_to_prior_median_ratio"]
            )
        ),
        "prior_event_ids": prior_ids,
        "recent_event_ids": recent_ids,
        "neighbor_count": int(
            features["neighbor_count"]
        ),
        "neighbor_evidence_ids": prior_evidence_ids,
        "event_evidence_id": current_evidence_id,
        "source_pointer": current_source_pointer,
        "evidence_ids": (
            [current_evidence_id]
            + prior_evidence_ids
        )
    }

    # STEP 5: Fallback for insufficient history.
    if features["prior_account_event_count"] < MIN_HISTORY:
        result = {
            "status": "insufficient_history",
            **base_fields,
            **policy_fields(
                resources,
                "POL-03"
            ),
            "policy_status": "insufficient_history",
            "human_decision": "not_decided_by_model",
            "fallback_action": "hold_from_ranked_queue",
            "fallback_reason": (
                "Fewer than three earlier payments are "
                "available for this account. Model scoring "
                "is not used for ranking."
            ),
            "model_scoring": "skipped",
            "queue_eligible": False,
            "missing_evidence_event_ids": (
                missing_evidence_ids
            )
        }
        return result

    # STEP 6: Fallback for incomplete historical evidence.
    if missing_evidence_ids:
        result = {
            "status": "evidence_incomplete",
            **base_fields,
            "policy_id": "",
            "policy_evidence_id": "",
            "policy_text": "",
            "policy_source_pointer": "",
            "policy_status": "evidence_incomplete",
            "human_decision": "pending_review",
            "fallback_action": "manual_review",
            "fallback_reason": (
                "One or more earlier payment events cannot "
                "be traced to complete source evidence. "
                "Automatic scoring is paused."
            ),
            "model_scoring": "skipped",
            "queue_eligible": False,
            "missing_evidence_event_ids": (
                missing_evidence_ids
            )
        }
        return result

    # STEP 7: Complete evidence is available.
    # Use the existing Day 13 inference and saved models.
    result = base.infer_one(
        record,
        resources
    )
    if result.get("status") != "ok":
        result.update({
            "fallback_action": "reject_input",
            "fallback_reason": result.get(
                "message",
                "Inference validation failed."
            ),
            "model_scoring": "skipped",
            "queue_eligible": False
        })
        return result

    # Replace generated historical references with
    # the actual evidence IDs from past_features.csv.
    result["neighbor_evidence_ids"] = (
        prior_evidence_ids
    )
    result["evidence_ids"] = (
        [current_evidence_id]
        + prior_evidence_ids
    )
    if result.get("policy_evidence_id"):
        result["evidence_ids"].append(
            result["policy_evidence_id"]
        )
    result.update({
        "source_pointer": current_source_pointer,
        "fallback_action": "none",
        "fallback_reason": "",
        "model_scoring": "completed",
        "queue_eligible": True,
        "missing_evidence_event_ids": []
    })
    return result
