
import os
import sys
import argparse
import pandas as pd

PROJECT_ROOT = os.getcwd()

SRC_PATH = os.path.join(PROJECT_ROOT, "SRC")

if not os.path.isdir(os.path.join(PROJECT_ROOT, "Output")):
    raise FileNotFoundError(
        "Run this script from the project root containing Output and SRC."
    )

if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

import payment_inference_pipeline as pipeline
import day14_failure_handling as fallback
import day18_policy_queue as policy_queue

REQUIRED_COLUMNS = [
    "event_id",
    "account_id",
    "event_time",
    "amount",
    "chronological_block",
    "evaluation_block"
]

def main():

    parser = argparse.ArgumentParser(
        description="Payment Anomaly Review Assistant"
    )

    parser.add_argument(
        "input_csv",
        help="Input payment CSV file"
    )

    parser.add_argument(
        "--output",
        default=os.path.join(
            "todays output",
            "payment_assessment.csv"
        )
    )

    args = parser.parse_args()

    # Read CSV input

    input_data = pd.read_csv(args.input_csv)

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in input_data.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns: " + str(missing_columns)
        )

    # Only permitted inference fields are used.

    input_data = input_data[REQUIRED_COLUMNS].copy()

    if input_data.empty:
        raise ValueError("Input CSV contains no records.")

    # Load frozen project resources.

    resources = pipeline.load_resources()

    evidence_lookup = fallback.load_evidence_lookup()

    # Perform inference and fallback handling.

    inference_results = []

    for record in input_data.to_dict("records"):

        result = fallback.infer_with_fallback(
            record,
            resources,
            evidence_lookup
        )

        inference_results.append(result)

    result = pd.DataFrame(inference_results)

    # Apply policy eligibility and queue rules.

    result = policy_queue.rank_eligible_queues(
        result,
        min_queue_size=10
    )

    # Save full assessment.

    output_path = os.path.abspath(args.output)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    result.to_csv(
        output_path,
        index=False
    )

    # Save selected human-review queue separately.

    queue = result[
        result["policy_selected_for_review"] == True
    ].copy()

    queue_path = (
        os.path.splitext(output_path)[0]
        + "_ranked_queue.csv"
    )

    queue.to_csv(
        queue_path,
        index=False
    )

    print("Assessment records:", len(result))

    print(
        "Policy-eligible records:",
        int(result["policy_eligible"].sum())
    )

    print(
        "Records selected for human review:",
        len(queue)
    )

    print("Assessment saved:", output_path)

    print("Review queue saved:", queue_path)

    print(
        "The system supports human review. "
        "It does not automatically declare fraud or block payments."
    )

if __name__ == "__main__":
    main()
