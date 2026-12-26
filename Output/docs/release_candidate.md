
# Day 19 – Release Candidate

## Project

Payment Anomaly Review Assistant

## Selected Revision

D18-9d5762f1d846f1f5

## Selected Model Settings

- Selected weight: 0.002
- Score formula: component_score = neural_score + (selected_weight * linear_score)
- Evaluation metric: Precision@10

## Clean Rehearsal Result

PASS

## Included Components

1. Frozen baseline model.
2. Frozen neural priority model.
3. Selected component settings.
4. Payment inference pipeline.
5. Insufficient-history fallback.
6. Policy-aware queue ranking.
7. Historical payment data.
8. Historical feature evidence.
9. Policy reference data.
10. Sample input CSV.
11. README and model card.
12. Clean-run log.
13. Expected sample output.

## Execution Instructions

Install dependencies:

    python -m pip install -r requirements.txt

Run the sample assessment:

    python run_payment_review.py sample_input.csv --output assessment.csv

## Known Limitations

1. The sealed EVAL-3 test split contains 35 routine POL-04 records.
2. All routine records are excluded by the policy gate.
3. No eligible test queue of at least ten records exists.
4. Precision@10 is not calculable for EVAL-3.
5. Accounts with fewer than three earlier events are held.
6. Model scoring is skipped for insufficient-history accounts.
7. At least ten eligible records are required for ranking.
8. The system supports human review and does not automatically block payments.
9. External distribution permission must be confirmed because no licence file was supplied.

## Human Review Boundary

The system prioritises payment events using model scores,
historical evidence and policy eligibility.

It does not automatically declare fraud or block transactions.
Final decisions remain with human reviewers.
