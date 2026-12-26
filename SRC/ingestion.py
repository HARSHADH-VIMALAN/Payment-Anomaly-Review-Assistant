
import math
import pandas as pd
from datetime import datetime, timezone
PAYMENT_FIELDS = [
    "event_id",
    "account_id",
    "event_time",
    "amount",
    "review_label",
    "policy_id"
]
VALID_LABELS = [
    "review",
    "routine",
    "insufficient_history"
]
def clean_value(value):
    if pd.isna(value):
        return ""
    return str(value).strip()
def parse_payment_batch(records, source_name, valid_policy_ids):
    data = pd.DataFrame(
        records,
        columns=PAYMENT_FIELDS
    )
    data["raw_locator"] = [
        f"{source_name}:row_{line}"
        for line in range(2, len(data) + 2)
    ]
    data["_event_id_key"] = (
        data["event_id"]
        .apply(clean_value)
    )
    duplicate_mask = (
        data["_event_id_key"].ne("")
        & data.duplicated(
            subset=["_event_id_key"],
            keep="first"
        )
    )
    first_indices = {}
    for index, row in data.iterrows():
        event_id = row["_event_id_key"]
        if event_id and event_id not in first_indices:
            first_indices[event_id] = index
    accepted_records = []
    rejected_records = []
    duplicate_records = []
    for index, row in data[duplicate_mask].iterrows():
        event_id = row["_event_id_key"]
        first_index = first_indices[event_id]
        first_row = data.loc[first_index]
        same_record = all(
            clean_value(row[field]) == clean_value(first_row[field])
            for field in PAYMENT_FIELDS
        )
        if same_record:
            duplicate_records.append({
                "event_id": event_id,
                "raw_locator": row["raw_locator"],
                "duplicate_of_locator": first_row["raw_locator"],
                "reason": "exact_duplicate_event_id",
                "handling": "Excluded; original record retained."
            })
        else:
            rejected_records.append({
                "source_id_or_raw_row": event_id,
                "raw_locator": row["raw_locator"],
                "reason": "conflicting_duplicate_event_id",
                "handling": "Rejected because the event ID has conflicting fields."
            })
    remaining = data.loc[~duplicate_mask]
    for _, row in remaining.iterrows():
        errors = []
        event_id = clean_value(row["event_id"])
        account_id = clean_value(row["account_id"])
        event_time = clean_value(row["event_time"])
        review_label = clean_value(row["review_label"])
        policy_id = clean_value(row["policy_id"])
        if not event_id:
            errors.append("missing_event_id")
        if not account_id:
            errors.append("missing_account_id")
        try:
            parsed_time = datetime.fromisoformat(
                event_time.replace("Z", "+00:00")
            )
            if parsed_time.tzinfo is not None:
                parsed_time = (
                    parsed_time.astimezone(timezone.utc)
                    .replace(tzinfo=None)
                )
            normalized_time = parsed_time.isoformat(
                timespec="seconds"
            )
        except Exception:
            normalized_time = ""
            errors.append("invalid_event_time")
        try:
            amount = float(row["amount"])
            if not math.isfinite(amount) or amount <= 0:
                errors.append("nonpositive_or_invalid_amount")
        except (ValueError, TypeError):
            amount = None
            errors.append("nonpositive_or_invalid_amount")
        if review_label not in VALID_LABELS:
            errors.append("invalid_review_label")
        if policy_id not in valid_policy_ids:
            errors.append("invalid_policy_id")
        if errors:
            rejected_records.append({
                "source_id_or_raw_row": (
                    event_id if event_id else "missing_event_id"
                ),
                "raw_locator": row["raw_locator"],
                "reason": ";".join(errors),
                "handling": "Rejected and excluded from the normalized ledger."
            })
        else:
            accepted_records.append({
                "event_id": event_id,
                "account_id": account_id,
                "event_time": normalized_time,
                "amount": round(amount, 2),
                "review_label": review_label,
                "policy_id": policy_id
            })
    accepted_data = pd.DataFrame(
        accepted_records,
        columns=PAYMENT_FIELDS
    )
    accepted_data = accepted_data.sort_values(
        ["event_time", "account_id", "event_id"]
    ).reset_index(drop=True)
    rejected_data = pd.DataFrame(
        rejected_records,
        columns=[
            "source_id_or_raw_row",
            "raw_locator",
            "reason",
            "handling"
        ]
    )
    duplicate_data = pd.DataFrame(
        duplicate_records,
        columns=[
            "event_id",
            "raw_locator",
            "duplicate_of_locator",
            "reason",
            "handling"
        ]
    )
    return accepted_data, rejected_data, duplicate_data
