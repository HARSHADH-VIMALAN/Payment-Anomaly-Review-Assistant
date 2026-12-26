# Payment Anomaly Review Assistant

## Project Overview

The Payment Anomaly Review Assistant prioritises payment events
for human review using historical evidence, model scores and policy rules.

The system does not automatically declare fraud or block payments.

## Setup Instructions

Run commands from the main project folder containing Output and SRC.

Install dependencies:

    python -m pip install -r requirements.txt

Run the sample assessment:

    python run_payment_review.py sample_input.csv --output assessment.csv

## Required Input Columns

- event_id
- account_id
- event_time
- amount
- chronological_block
- evaluation_block

Additional columns are ignored during inference.

Review labels, reasons, hidden flags and future events are excluded.

## Sample Input

File: sample_input.csv

Known-history event: EVT-A14-007

## Expected Output

Event: EVT-A14-007

Expected status: ok

Expected policy: POL-01

Expected policy status: review

Expected component score: 0.9978067834822716

Expected historical neighbours: 6

At least ten eligible records are required to create a ranked queue.

## Final Evaluation Metrics

    split evaluation_block chronological_block  total_test_events  model_scored_events  eligible_candidates  reviewed_top_n  precision_denominator  correct_reviews_top10  precision_at_10                          metric_status  routine_policy_excluded_count  insufficient_history_held_count  evidence_incomplete_count  label_policy_discrepancy_count    selected_revision                                                  parent_revision  selected_weight
     test           EVAL-3             BLOCK-3                 35                   35                    0               0                      0                    NaN              NaN       not_calculable_no_eligible_queue                             35                                0                          0                               0 D18-9d5762f1d846f1f5 35302e29cb9e3b4a9cc6dce8257e3455a57a607cf0b08ae12a003672fbfd5185            0.002
     test           EVAL-3             OVERALL                 35                   35                    0               0                      0                    NaN              NaN not_calculable_no_valid_eligible_queue                             35                                0                          0                               0 D18-9d5762f1d846f1f5 35302e29cb9e3b4a9cc6dce8257e3455a57a607cf0b08ae12a003672fbfd5185            0.002

## Evaluation Limitation

The sealed EVAL-3 test split contains 35 routine POL-04 records.
All are excluded by the policy gate.
Precision@10 is therefore not calculable for this split, not zero.

## Policy Rules

- POL-01: Eligible review records with complete evidence.
- POL-04: Routine records are excluded.
- POL-03: Insufficient-history records are held.
- Evidence-incomplete records are held for manual review.
- A minimum of ten eligible records is required for ranking.

## Known Limitations

1. The sealed test split does not contain ten eligible records.
2. Precision@10 cannot be calculated for EVAL-3.
3. Historical neighbour evidence depends on the supplied ledger.
4. The system supports human review and does not automatically block payments.