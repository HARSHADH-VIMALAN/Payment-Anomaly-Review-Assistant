
import pandas as pd
import statistics

def build_past_features(payment_data, window_minutes=10):

    data = payment_data.copy()

    data["event_time"] = pd.to_datetime(
        data["event_time"],
        errors="raise"
    )

    data["amount"] = pd.to_numeric(
        data["amount"],
        errors="raise"
    )

    data = data.sort_values(
        ["account_id", "event_time", "event_id"]
    ).reset_index(drop=True)

    results = []

    for _, current in data.iterrows():

        current_time = current["event_time"]
        account_id = current["account_id"]

        earlier = data[
            (data["account_id"] == account_id) &
            (data["event_time"] < current_time)
        ].copy()

        window_start = (
            current_time -
            pd.Timedelta(minutes=window_minutes)
        )

        recent = earlier[
            earlier["event_time"] >= window_start
        ].copy()

        prior_count = len(earlier)
        recent_count = len(recent)

        if prior_count > 0:
            prior_median = statistics.median(
                earlier["amount"].tolist()
            )
        else:
            prior_median = None

        if prior_median is not None and prior_median != 0:
            amount_ratio = (
                current["amount"] / prior_median
            )
        else:
            amount_ratio = None

        prior_ids = ";".join(
            earlier["event_id"].astype(str).tolist()
        )

        recent_ids = ";".join(
            recent["event_id"].astype(str).tolist()
        )

        results.append({
            "event_id": current["event_id"],
            "account_id": account_id,
            "event_time": current_time,
            "amount": current["amount"],
            "prior_account_event_count": prior_count,
            "prior_event_count_10m": recent_count,
            "prior_median_amount": prior_median,
            "amount_to_prior_median_ratio": amount_ratio,
            "prior_event_ids": prior_ids,
            "recent_event_ids": recent_ids,
            "source_pointer": (
                "Output/ledger.csv#event_id=" +
                str(current["event_id"])
            ),
            "event_evidence_id": (
                "PAY-" + str(current["event_id"])
            ),
            "policy_id": current["policy_id"],
            "policy_evidence_id": (
                "POLICY-" + str(current["policy_id"])
            ),
            "review_label": current["review_label"]
        })

    return pd.DataFrame(results)
