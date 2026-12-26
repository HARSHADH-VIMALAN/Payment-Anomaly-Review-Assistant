
from pathlib import Path
import sys
import json
import shutil
import traceback
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "SRC"))
import payment_inference_pipeline as pipeline
OUTPUT_DIR = PROJECT_DIR / "todays output"
OUTPUT_DIR.mkdir(exist_ok=True)
try:
    print("DAY 15 DEVELOPMENT REPLAY")
    print("Project:", PROJECT_DIR)
    # Load the real saved resources.
    resources = pipeline.load_resources()
    print("Saved model resources loaded.")
    # Run the actual development validation function.
    summary, metrics, predicted = (
        pipeline.run_development_validation(resources)
    )
    print("Development validation completed.")
    # Map actual pipeline outputs to Day 15 filenames.
    output_mapping = {
        "ranked_review_queue.csv":
            "day15_ranked_review_queue.csv",
        "development_precision_at_10.csv":
            "day15_precision_at_10.csv",
        "development_inference_all.csv":
            "day15_development_inference.csv",
        "development_validation.json":
            "day15_development_validation.json"
    }
    for original_name, day15_name in output_mapping.items():
        original_path = OUTPUT_DIR / original_name
        destination_path = OUTPUT_DIR / day15_name
        if not original_path.is_file():
            raise FileNotFoundError(
                "Pipeline output missing: "
                + str(original_path)
            )
        shutil.copy2(
            original_path,
            destination_path
        )
        print("Saved:", destination_path.name)
    # Save an additional replay summary.
    replay_summary = {
        "replay_status": "completed",
        "development_records": int(len(predicted)),
        "evaluation_queues": int(len(metrics)),
        "average_precision_at_10": float(
            metrics["precision_at_10"].mean()
        ),
        "final_test_used": summary.get(
            "final_test_used",
            False
        )
    }
    with open(
        OUTPUT_DIR / "day15_replay_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            replay_summary,
            file,
            indent=4
        )
    print("\nREPLAY SUMMARY")
    print(json.dumps(replay_summary, indent=4))
except Exception:
    print("\nDEVELOPMENT REPLAY FAILED.")
    traceback.print_exc()
    sys.exit(1)
