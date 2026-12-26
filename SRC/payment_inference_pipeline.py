import os
import json
import pandas as pd
import numpy as np
import argparse
INPUT_DIR = "Output"
OUTPUT_DIR = "todays output"
BASE_FEATURES = [
    "amount",
    "prior_account_event_count",
    "prior_event_count_10m",
    "prior_median_amount",
    "amount_to_prior_median_ratio"
]
def ensure_dirs():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

def read_csv_required(filename, required_columns):
    path = os.path.join(INPUT_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Required input file not found: {path}"
        )
    data = pd.read_csv(path)
    missing = [
        column
        for column in required_columns
        if column not in data.columns
    ]
    if missing:
        raise ValueError(
            f"{filename} is missing columns: {missing}"
        )
    return data

def load_resources():
    ledger = read_csv_required(
        "ledger.csv",
        [
            "event_id",
            "account_id",
            "event_time",
            "amount"
        ]
    )

    # Load only permitted historical payment fields.
    ledger = ledger[
        [
            "event_id",
            "account_id",
            "event_time",
            "amount"
        ]
    ].copy()
    ledger["event_id"] = ledger["event_id"].astype(str)
    ledger["account_id"] = ledger["account_id"].astype(str)
    ledger["event_time"] = pd.to_datetime(
        ledger["event_time"],
        errors="coerce"
    )
    ledger["amount"] = pd.to_numeric(
        ledger["amount"],
        errors="coerce"
    )
    if ledger[
        [
            "event_id",
            "account_id",
            "event_time",
            "amount"
        ]
    ].isna().any().any():
        raise ValueError(
            "ledger.csv contains missing or invalid values."
        )
    if ledger["event_id"].duplicated().any():
        raise ValueError(
            "ledger.csv contains duplicate event IDs."
        )
    past = read_csv_required(
        "past_features.csv",
        [
            "event_id",
            "account_id",
            "event_time",
            *BASE_FEATURES,
            "prior_event_ids"
        ]
    )
    past = past[
        [
            "event_id",
            "account_id",
            "event_time",
            *BASE_FEATURES,
            "prior_event_ids"
        ]
    ].copy()
    past["event_id"] = past["event_id"].astype(str)
    past["account_id"] = past["account_id"].astype(str)
    past["event_time"] = pd.to_datetime(
        past["event_time"],
        errors="coerce"
    )
    for column in BASE_FEATURES:
        past[column] = pd.to_numeric(
            past[column],
            errors="coerce"
        )
    past_lookup = past.set_index(
        "event_id",
        drop=False
    )
    cards = read_csv_required(
        "policy_cards.csv",
        [
            "evidence_id",
            "policy_id",
            "policy_text",
            "source_pointer"
        ]
    )
    cards = cards[
        [
            "evidence_id",
            "policy_id",
            "policy_text",
            "source_pointer"
        ]
    ].copy()
    cards["policy_id"] = cards["policy_id"].astype(str)
    policy_lookup = (
        cards.drop_duplicates("policy_id")
        .set_index("policy_id")
        .to_dict("index")
    )
    settings_path = os.path.join(
        INPUT_DIR,
        "selected_component_settings.json"
    )
    if not os.path.exists(settings_path):
        raise FileNotFoundError(
            "selected_component_settings.json is missing."
        )
    with open(
        settings_path,
        "r",
        encoding="utf-8"
    ) as file:
        settings = json.load(file)
    weight = float(settings["selected_weight"])
    if not np.isclose(weight, 0.002):
        raise ValueError(
            "The saved Day 12 selected weight is not 0.002."
        )
    baseline_path = os.path.join(
        INPUT_DIR,
        "queue_baseline_model.npz"
    )
    neural_path = os.path.join(
        INPUT_DIR,
        "neural_priority_model.npz"
    )
    if not os.path.exists(baseline_path):
        raise FileNotFoundError(
            "queue_baseline_model.npz is missing."
        )
    if not os.path.exists(neural_path):
        raise FileNotFoundError(
            "neural_priority_model.npz is missing."
        )
    baseline = np.load(
        baseline_path,
        allow_pickle=False
    )
    neural = np.load(
        neural_path,
        allow_pickle=False
    )
    return (
        ledger,
        past,
        past_lookup,
        policy_lookup,
        weight,
        baseline,
        neural
    )

def clean_text(value):
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    return str(value).strip()

def validate_event(record):
    required = [
        "event_id",
        "account_id",
        "event_time",
        "amount"
    ]
    missing = [
        column
        for column in required
        if clean_text(record.get(column, "")) == ""
    ]
    if missing:
        return {
            "status": "missing_input",
            "event_id": clean_text(
                record.get("event_id")
            ),
            "missing_fields": missing,
            "message": (
                "Required input field(s) missing; "
                "inference was not run."
            )
        }
    try:
        timestamp = pd.to_datetime(
            record["event_time"],
            errors="raise"
        )
    except Exception:
        return {
            "status": "invalid_input",
            "event_id": clean_text(
                record.get("event_id")
            ),
            "missing_fields": [],
            "message": "event_time must be a valid timestamp."
        }
    try:
        amount = float(record["amount"])
        if not np.isfinite(amount) or amount <= 0:
            raise ValueError
    except Exception:
        return {
            "status": "invalid_input",
            "event_id": clean_text(
                record.get("event_id")
            ),
            "missing_fields": [],
            "message": (
                "amount must be a finite positive number."
            )
        }

    if (
        not clean_text(record["event_id"])
        or not clean_text(record["account_id"])
    ):
        return {
            "status": "invalid_input",
            "event_id": clean_text(
                record.get("event_id")
            ),
            "missing_fields": [],
            "message": (
                "event_id and account_id must be non-empty."
            )
        }

    return {
        "status": "valid",
        "event_time_parsed": timestamp,
        "amount_parsed": amount
    }


def build_features(record, ledger, past_lookup):

    event_time = pd.to_datetime(
        record["event_time"],
        errors="raise"
    )

    account_id = str(record["account_id"]).strip()
    amount = float(record["amount"])

    # Strictly earlier events from the same account only.
    # Same-time and later events are excluded.

    earlier = ledger[
        (ledger["account_id"] == account_id)
        &
        (ledger["event_time"] < event_time)
    ].copy()

    earlier = earlier.sort_values(
        ["event_time", "event_id"],
        kind="mergesort"
    )

    window_start = (
        event_time - pd.Timedelta(minutes=10)
    )

    recent = earlier[
        earlier["event_time"] >= window_start
    ].copy()

    prior_count = int(len(earlier))
    recent_count = int(len(recent))

    if prior_count:
        prior_median = float(
            earlier["amount"].median()
        )
    else:
        prior_median = np.nan

    if prior_count and prior_median != 0:
        ratio = amount / prior_median
    else:
        ratio = np.nan

    prior_ids = (
        earlier["event_id"].astype(str).tolist()
    )

    # Build historical neighbour features.

    neighbor_rows = []

    for prior_id in prior_ids:

        if prior_id not in past_lookup.index:
            continue

        history = past_lookup.loc[prior_id]

        if isinstance(history, pd.DataFrame):
            history = history.iloc[0]

        if (
            str(history["account_id"]) == account_id
            and pd.to_datetime(history["event_time"]) < event_time
        ):

            neighbor_rows.append(
                history[BASE_FEATURES].to_dict()
            )

    neighbor_frame = pd.DataFrame(
        neighbor_rows,
        columns=BASE_FEATURES
    )

    neighbor_count = len(neighbor_frame)

    features = {
        "amount": amount,
        "prior_account_event_count": prior_count,
        "prior_event_count_10m": recent_count,
        "prior_median_amount": prior_median,
        "amount_to_prior_median_ratio": ratio,
        "neighbor_count": neighbor_count
    }

    for column in BASE_FEATURES:

        if neighbor_count:
            features["neighbor_mean_" + column] = float(
                neighbor_frame[column].mean()
            )
        else:
            features["neighbor_mean_" + column] = np.nan

    recent_ids = (
        recent["event_id"].astype(str).tolist()
    )

    return features, prior_ids, recent_ids


def score_models(features, baseline, neural):

    # Linear baseline model.

    baseline_columns = (
        baseline["feature_columns"].astype(str).tolist()
    )

    baseline_x = pd.DataFrame([
        {
            column: features.get(column, np.nan)
            for column in baseline_columns
        }
    ])

    baseline_x = baseline_x.replace(
        [np.inf, -np.inf],
        np.nan
    )

    baseline_x = baseline_x.fillna(
        dict(
            zip(
                baseline_columns,
                baseline["training_medians"]
            )
        )
    )

    baseline_x = (
        baseline_x.to_numpy(dtype=float)
        - baseline["feature_means"]
    ) / baseline["feature_stds"]

    baseline_x = np.column_stack([
        np.ones(len(baseline_x)),
        baseline_x
    ])

    linear_logit = (
        baseline_x @ baseline["weights"]
    )

    linear_score = float(
        1.0 / (
            1.0 + np.exp(
                -np.clip(linear_logit, -500, 500)
            )
        )[0]
    )

    # Neural priority model.

    neural_columns = (
        neural["feature_columns"].astype(str).tolist()
    )

    neural_x = pd.DataFrame([
        {
            column: features.get(column, np.nan)
            for column in neural_columns
        }
    ])

    neural_x = neural_x.replace(
        [np.inf, -np.inf],
        np.nan
    )

    neural_x = neural_x.fillna(
        dict(
            zip(
                neural_columns,
                neural["feature_medians"]
            )
        )
    )

    neural_x = (
        neural_x.to_numpy(dtype=float)
        - neural["feature_means"]
    ) / neural["feature_stds"]

    hidden = np.maximum(
        0,
        neural_x @ neural["W1"] + neural["b1"]
    )

    neural_logit = (
        hidden @ neural["W2"] + neural["b2"]
    )

    neural_score = float(
        1.0 / (
            1.0 + np.exp(
                -np.clip(neural_logit, -500, 500)
            )
        )[0, 0]
    )

    return linear_score, neural_score


def infer_one(record, resources):

    (
        ledger,
        past,
        past_lookup,
        policy_lookup,
        weight,
        baseline,
        neural
    ) = resources

    check = validate_event(record)

    if check["status"] != "valid":
        return check

    event_id = str(record["event_id"]).strip()
    account_id = str(record["account_id"]).strip()

    event_time = check["event_time_parsed"]
    amount = check["amount_parsed"]

    # Prevent event ID collision with different payment details.

    collision = ledger[
        ledger["event_id"] == event_id
    ]

    if len(collision):

        same = (
            str(collision.iloc[0]["account_id"]) == account_id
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
                )
            }

    features, prior_ids, recent_ids = build_features(
        {
            "event_time": event_time,
            "account_id": account_id,
            "amount": amount
        },
        ledger,
        past_lookup
    )

    linear_score, neural_score = score_models(
        features,
        baseline,
        neural
    )

    # Day 12 selected component.

    component_score = (
        neural_score + weight * linear_score
    )

    # Apply the supplied fictional policy rules.
    if features["prior_account_event_count"] < 3:
        policy_id = "POL-03"
        policy_status = "insufficient_history"
    elif features["prior_event_count_10m"] >= 2:
        policy_id = "POL-01"
        policy_status = "review"
    else:
        policy_id = "POL-04"
        policy_status = "routine"
    policy = policy_lookup.get(
        policy_id,
        {}
    )
    event_evidence_id = "PAY-" + event_id
    evidence_ids = [event_evidence_id]
    if policy.get("evidence_id"):
        evidence_ids.append(
            str(policy["evidence_id"])
        )
    output = {
        "status": "ok",
        "event_id": event_id,
        "account_id": account_id,
        "event_time": event_time.isoformat(),
        "chronological_block": (
            clean_text(
                record.get("chronological_block")
            ) or "UNASSIGNED"
        ),
        "evaluation_block": (
            clean_text(
                record.get("evaluation_block")
            ) or "UNASSIGNED"
        ),
        "amount": amount,
        "prior_account_event_count": (
            features["prior_account_event_count"]
        ),
        "prior_event_count_10m": (
            features["prior_event_count_10m"]
        ),
        "prior_median_amount": (
            None
            if pd.isna(features["prior_median_amount"])
            else features["prior_median_amount"]
        ),

        "amount_to_prior_median_ratio": (
            None
            if pd.isna(
                features["amount_to_prior_median_ratio"]
            )
            else features["amount_to_prior_median_ratio"]
        ),
        "prior_event_ids": prior_ids,
        "recent_event_ids": recent_ids,
        "neighbor_count": features["neighbor_count"],
        "neighbor_evidence_ids": [
            "PAY-" + event_id
            for event_id in prior_ids
        ],
        "source_pointer": (
            "Output/ledger.csv#event_id=" + event_id
        ),
        "event_evidence_id": event_evidence_id,
        "linear_score": linear_score,
        "neural_score": neural_score,
        "selected_weight": weight,
        "baseline_contribution": (
            weight * linear_score
        ),
        "component_score": component_score,
        "policy_status": policy_status,
        "policy_id": policy_id,
        "policy_evidence_id": (
            policy.get("evidence_id", "")
        ),
        "policy_text": (
            policy.get("policy_text", "")
        ),
        "policy_source_pointer": (
            policy.get("source_pointer", "")
        ),
        "evidence_ids": evidence_ids,

        # The system recommendation is not the human decision.
        "human_decision": (
            "pending_review"
            if policy_status == "review"
            else "not_decided_by_model"
        )
    }
    return output

def run_records(records, resources):
    outputs = [
        infer_one(record, resources)
        for record in records
    ]
    # Rank successful events separately within each block.
    valid_positions = [
        index
        for index, result in enumerate(outputs)
        if result.get("status") == "ok"
    ]
    by_block = {}
    for index in valid_positions:
        block = outputs[index]["chronological_block"]
        by_block.setdefault(
            block,
            []
        ).append(index)
    for block, positions in by_block.items():
        # A ranked review queue needs at least ten candidates.
        if len(positions) < 10:
            for index in positions:
                outputs[index]["component_rank"] = None
                outputs[index]["review_queue_position"] = None
                outputs[index]["selected_for_human_review"] = False
                outputs[index]["ranking_status"] = (
                    "not_ranked_queue_below_minimum_10"
                )
            continue
        ordered = sorted(
            positions,
            key=lambda index: (
                -outputs[index]["component_score"],
                outputs[index]["event_id"]
            )
        )
        for rank, index in enumerate(
            ordered,
            start=1
        ):
            outputs[index]["component_rank"] = rank
            outputs[index]["review_queue_position"] = (
                rank if rank <= 10 else None
            )
            outputs[index]["selected_for_human_review"] = (
                rank <= 10
            )
            outputs[index]["ranking_status"] = "ranked_queue"
    return outputs

def read_jsonl(path):
    records = []
    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:
        for line_number, line in enumerate(
            file,
            start=1
        ):
            if line.strip():
                try:
                    records.append(
                        json.loads(line)
                    )
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON on line {line_number}: {error}"
                    )
    return records

def write_jsonl(path, records):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    default=str
                ) + "\n"
            )

def run_development_validation(resources):
    # Read the saved Day 12 component reference.
    component = read_csv_required(
        "component.csv",
        [
            "event_id",
            "event_time",
            "chronological_block",
            "evaluation_block",
            "account_id",
            "amount",
            "review_label",
            "linear_score",
            "neural_score",
            "component_score",
            "component_rank"
        ]
    )
    # Only EVAL-2 development rows are selected.
    component = component[
        component["evaluation_block"].astype(str) == "EVAL-2"
    ].copy()
    if component.empty:
        raise ValueError(
            "component.csv contains no EVAL-2 development records."
        )
    if component["event_id"].nunique() != len(component):
        raise ValueError(
            "Duplicate event IDs in development reference."
        )
    records = component[
        [
            "event_id",
            "account_id",
            "event_time",
            "amount",
            "chronological_block",
            "evaluation_block"
        ]
    ].to_dict("records")
    outputs = run_records(
        records,
        resources
    )
    predicted = pd.DataFrame(outputs)
    merged = component.merge(
        predicted,
        on="event_id",
        suffixes=("_reference", "_pipeline"),
        validate="one_to_one"
    )
    # Check the saved model scores.
    for column in [
        "linear_score",
        "neural_score",
        "component_score"
    ]:
        difference = np.max(
            np.abs(
                merged[column + "_reference"]
                -
                merged[column + "_pipeline"]
            )
        )
        if difference > 1e-9:
            raise AssertionError(
                f"{column} does not match saved reference. "
                f"Maximum difference: {difference}"
            )
    # Check saved Day 12 ranks.
    rank_match = (
        merged["component_rank_reference"].astype(int)
        ==
        merged["component_rank_pipeline"].astype(int)
    ).all()
    if not rank_match:
        raise AssertionError(
            "Pipeline ranks do not match saved Day 12 ranks."
        )
    # Check that every ranked queue has at least ten candidates.
    queue_sizes = (
        component.groupby("chronological_block")
        .size()
        .to_dict()
    )
    if any(
        int(size) < 10
        for size in queue_sizes.values()
    ):
        raise AssertionError(
            f"Each ranked queue must have at least 10 events: {queue_sizes}"
        )
    # Select the first ten events from each chronological block.
    top_rows = (
        predicted.sort_values(
            [
                "chronological_block",
                "component_rank",
                "event_id"
            ],
            kind="mergesort"
        )
        .groupby(
            "chronological_block",
            sort=True
        )
        .head(10)
        .copy()
    )
    top_rows["review_queue_position"] = (
        top_rows["component_rank"]
    )
    top_rows["selected_for_human_review"] = True
    top_rows.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "ranked_review_queue.csv"
        ),
        index=False
    )
    predicted.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "development_inference_all.csv"
        ),
        index=False
    )
    # Labels are joined only after inference for metric calculation.
    metric_rows = []
    label_map = (
        component.set_index("event_id")["review_label"]
        .to_dict()
    )
    for block, group in top_rows.groupby(
        "chronological_block"
    ):
        labels = pd.to_numeric(
            group["event_id"].map(label_map),
            errors="coerce"
        )
        positives = int(
            (labels == 1).sum()
        )
        denominator = min(
            10,
            len(group)
        )
        metric_rows.append({
            "chronological_block": block,
            "queue_candidate_count": int(
                queue_sizes[block]
            ),
            "reviewed_top_n": denominator,
            "correct_review_labels_in_top_n": positives,
            "precision_at_10": (
                positives / denominator
                if denominator
                else np.nan
            ),
            "false_positives_in_top_n": (
                denominator - positives
            )
        })
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "development_precision_at_10.csv"
        ),
        index=False
    )
    summary = {
        "development_records": int(len(component)),
        "development_queues": int(
            component["chronological_block"].nunique()
        ),
        "queue_sizes": {
            str(key): int(value)
            for key, value in queue_sizes.items()
        },
        "score_max_absolute_difference": {
            column: float(
                np.max(
                    np.abs(
                        merged[column + "_reference"]
                        -
                        merged[column + "_pipeline"]
                    )
                )
            )
            for column in [
                "linear_score",
                "neural_score",
                "component_score"
            ]
        },
        "component_rank_match_all_records": bool(
            rank_match
        ),
        "average_precision_at_10": float(
            metrics["precision_at_10"].mean()
        ),
        "average_false_positives_top10": float(
            metrics["false_positives_in_top_n"].mean()
        ),
        "final_test_used": False,

        "note": (
            "Labels were used only after scoring to calculate "
            "the development metric. Labels, reasons and hidden "
            "flags were not inference features."
        )
    }
    with open(
        os.path.join(
            OUTPUT_DIR,
            "development_validation.json"
        ),
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=2
        )
    return summary, metrics, predicted

def main():
    parser = argparse.ArgumentParser(
        description="Payment Anomaly Review Assistant inference"
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input JSONL examples file"
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output JSONL results file"
    )
    args = parser.parse_args()
    ensure_dirs()
    resources = load_resources()
    records = read_jsonl(
        args.input
    )
    outputs = run_records(
        records,
        resources
    )
    write_jsonl(
        args.output,
        outputs
    )
    print("Input records:", len(records))
    print("Output records:", len(outputs))
    print(
        "Structured output saved:",
        args.output
    )
    for result in outputs:
        print(
            json.dumps(
                {
                    key: result.get(key)
                    for key in [
                        "event_id",
                        "status",
                        "policy_status",
                        "component_score",
                        "component_rank",
                        "selected_for_human_review",
                        "missing_fields"
                    ]
                    if key in result
                },
                default=str
            )
        )
if __name__ == "__main__":
    main()
