
import os
import pandas as pd
import json
INPUT_DIR = "Output"
OUTPUT_DIR = "todays output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load input files
ledger = pd.read_csv(os.path.join(INPUT_DIR, "ledger.csv"))
evaluation_blocks = pd.read_csv(os.path.join(INPUT_DIR, "evaluation_blocks.csv"))
past_features = pd.read_csv(os.path.join(INPUT_DIR, "past_features.csv"))

# Define chronological split mapping
split_mapping = {
    "EVAL-1": "train",
    "EVAL-2": "validation",
    "EVAL-3": "test"
}

# Create split information
split_data = evaluation_blocks.copy()
split_data["split"] = split_data["evaluation_block"].map(split_mapping)
if split_data["split"].isna().any():
    raise ValueError("Unknown evaluation block found.")

# Save split IDs
split_data.to_csv(
    os.path.join(OUTPUT_DIR, "split_ids.csv"),
    index=False
)

# Generate split counts
split_counts = (
    split_data.groupby("split")
    .size()
    .reset_index(name="record_count")
)
split_counts.to_csv(
    os.path.join(OUTPUT_DIR, "split_counts.csv"),
    index=False
)

# Generate label distribution audit
split_label_audit = (
    split_data.groupby(["split", "review_label"])
    .size()
    .reset_index(name="record_count")
)
split_label_audit.to_csv(
    os.path.join(OUTPUT_DIR, "split_label_audit.csv"),
    index=False
)

# Keep insufficient history records separate
insufficient_ids = ledger[
    ledger["review_label"] == "insufficient_history"
]
insufficient_ids.to_csv(
    os.path.join(OUTPUT_DIR, "insufficient_history_ids.csv"),
    index=False
)
print("Data splitting completed successfully.")
print(split_counts)
