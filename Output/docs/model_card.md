# Model Card – Payment Anomaly Review Assistant

## Model Purpose

Prioritise payment events for human review using historical
payment features, model scores and policy eligibility.

## Frozen Model Details

- Selected revision: D18-9d5762f1d846f1f5
- Selected weight: 0.002
- Score formula: component_score = neural_score + (selected_weight * linear_score)
- Evaluation metric: Precision@10

## Model Features

- amount
- prior_account_event_count
- prior_event_count_10m
- prior_median_amount
- amount_to_prior_median_ratio

## Output Information

- Linear score
- Neural score
- Component score
- Policy status
- Historical neighbour count
- Historical evidence IDs
- Policy eligibility
- Review queue position when ranking is permitted

## Safety and Policy Handling

1. Accounts with fewer than three earlier events are held.
2. Model scoring is skipped for insufficient-history accounts.
3. POL-04 routine records are excluded from ranking.
4. Evidence-incomplete records are held for manual review.
5. Only eligible POL-01 records with complete evidence can enter the queue.
6. Final decisions remain with human reviewers.

## Evaluation Results

    split evaluation_block chronological_block  total_test_events  model_scored_events  eligible_candidates  reviewed_top_n  precision_denominator  correct_reviews_top10  precision_at_10                          metric_status  routine_policy_excluded_count  insufficient_history_held_count  evidence_incomplete_count  label_policy_discrepancy_count    selected_revision                                                  parent_revision  selected_weight
     test           EVAL-3             BLOCK-3                 35                   35                    0               0                      0                    NaN              NaN       not_calculable_no_eligible_queue                             35                                0                          0                               0 D18-9d5762f1d846f1f5 35302e29cb9e3b4a9cc6dce8257e3455a57a607cf0b08ae12a003672fbfd5185            0.002
     test           EVAL-3             OVERALL                 35                   35                    0               0                      0                    NaN              NaN not_calculable_no_valid_eligible_queue                             35                                0                          0                               0 D18-9d5762f1d846f1f5 35302e29cb9e3b4a9cc6dce8257e3455a57a607cf0b08ae12a003672fbfd5185            0.002

## Evaluation Limitations

The sealed EVAL-3 split contains 35 routine POL-04 records.
No eligible ranked test queue is available.
Precision@10 is not calculable for this split.

## Known Limitations

- A minimum of ten eligible records is required per chronological block.
- Historical neighbour evidence depends on the supplied data.
- The model supports human review and does not automatically block payments.