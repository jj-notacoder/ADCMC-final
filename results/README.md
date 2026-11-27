# Results

Everything here was produced by the code and model in this repository.

Open [the report directory](index.html) to browse the formatted assessment reports. The saved held-back JSON results have been rendered as HTML without rescoring or changing the evaluation. To refresh all report pages from saved records, run `.venv\Scripts\python tools\refresh_reports.py` from the repository root.

## `water_plan_demo/`: the water-failure plan scorecard

This is the brief's required scorecard for `PLN-WTR-001`. Running `run_demo.ps1` creates it again. The live command also generates labelled review examples and diagnostic files; these are excluded from the submission snapshot.

| File | What it is |
|---|---|
| `PLN-WTR-001.scorecard.json` | the assessment: all 44 marks with their verified quotes and reasons, domain scores, total **74.63**, proposed verdict **Conditional**, 7 conditions and 4 review flags. No final verdict: that belongs to a person |
| `PLN-WTR-001.report.html` | the same assessment as a bilingual English/Arabic report for the reviewer |
| `reference_arithmetic.json` | the starter pack's reference marks run through the scoring code: 71.15, domain 8 = 50, Conditional, matching the brief's worked example |

The model used for this plan was trained on the other six expert-marked plans, so it never saw the water plan's marks.

## `calibration/`: how closely the model agrees with the experts

Each of the 7 expert-marked plans was marked by a model trained only on the *other* six. Its marks were then compared with the experts' marks: 308 criterion marks in total.

- `cross_validation_summary.json` holds all the measurements: overall, per domain, per criterion and per plan, plus the defect and robustness checks.
- `cross_validation_predictions.jsonl` holds every individual mark: the model's mark next to the expert's.

| Measure | Result |
|---|---|
| Agreement (quadratic weighted kappa) | 0.873 |
| Marks exactly right / within one point | 82.5% / 100% |
| Average error in the total score | 1.7 points |
| Verdicts right | 7 of 7, with no false pass |
| Automatic fails | 2 found out of 2, none invented |
| Planted defects caught | 11 of 11 |
| Robustness checks passed | 210 of 210 |

## `held_back_check/`: the six held-back plans

The starter pack's other six marked plans were never used to train the model. This model was run on them **once**, and the results are kept as they came out:

| Plan | Expert | Model |
|---|---|---|
| PLN-CHM-012 | Pass, 80.71 | Conditional, 77.86 (stricter than the expert) |
| PLN-EPI-016 | Conditional, 67.61 | Conditional, 69.16 |
| PLN-FUE-018 | Refused, 76.12 (automatic fail 9.2) | Refused, 75.83 (automatic fail 9.2) |
| PLN-PMP-015 | Conditional, 80.22 | Conditional, 81.44 |
| PLN-SEI-017 | Refused, 34.37 | Refused, 45.71 (too generous on the total) |
| PLN-TEL-022 | Conditional, 73.12 | Conditional, 72.00 |

Overall: agreement 0.899, 5 of 6 verdicts right, no plan passed that should not have, and an average error of 3.1 points in the total.

An earlier version had already been checked on these plans, and what we learned from its mistakes shaped later versions. So this is an honest second look, not a fresh independent test. A truly independent test would need new plans marked by experts.
