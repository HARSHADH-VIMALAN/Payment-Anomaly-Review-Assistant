
import os
import sys
import json
import argparse
if (
    not os.path.isfile("payment_inference_pipeline.py")
    and os.path.isfile("SRC/payment_inference_pipeline.py")
):
    sys.path.insert(
        0,
        os.path.abspath("SRC")
    )
import payment_inference_pipeline as pipeline
from day14_failure_handling import (
    load_evidence_lookup,
    infer_with_fallback
)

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
                        "Invalid JSON on line "
                        + str(line_number)
                        + ": "
                        + str(error)
                    )
    return records

def write_jsonl(path, records):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(
            folder,
            exist_ok=True
        )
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
                )
                + "\n"
            )

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Day 14 Payment Anomaly Review Assistant"
        )
    )
    parser.add_argument(
        "--input",
        required=True
    )
    parser.add_argument(
        "--output",
        required=True
    )
    args = parser.parse_args()
    resources = pipeline.load_resources()
    evidence_lookup = load_evidence_lookup()
    records = read_jsonl(
        args.input
    )
    outputs = []
    for record in records:
        result = infer_with_fallback(
            record,
            resources,
            evidence_lookup
        )
        outputs.append(result)
    write_jsonl(
        args.output,
        outputs
    )
    print("Day 14 inference completed.")
    print("Input records:", len(records))
    print("Output records:", len(outputs))
    print("Saved output:", args.output)
    for result in outputs:
        print(
            json.dumps(
                {
                    "event_id": result.get("event_id"),
                    "status": result.get("status"),
                    "policy_status": result.get(
                        "policy_status"
                    ),
                    "fallback_action": result.get(
                        "fallback_action"
                    ),
                    "model_scoring": result.get(
                        "model_scoring"
                    ),
                    "queue_eligible": result.get(
                        "queue_eligible"
                    )
                },
                default=str
            )
        )
if __name__ == "__main__":
    main()
