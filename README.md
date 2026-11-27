# Plan Desk Assessment

ADCMC / Khalifa University AI Innovation Challenge 02
Individual submission by Jesher Jebson. Confidential: share only with ADCMC.

Plan Desk Assessment reviews structured emergency response plans against the supplied rubric: 44 criteria across 10 weighted domains. It checks supporting quotations, compares facility and inventory claims with the supplied records, and proposes Pass, Conditional or Refused. A human reviewer confirms the final decision and records the reason for every score override.

## Submission contents

| Required deliverable | Included file or folder |
|---|---|
| Source code and one-command setup | `pda/`, `model/`, `config/`, `schemas/`, `splits/`, `requirements.lock`, and `run_demo.ps1` |
| Recorded demonstration | [submission.mp4](submission.mp4) |
| Reproducible live demonstration | The command below runs the supplied water-failure scenario |
| Technical summary, one page | [TECHNICAL_SUMMARY.pdf](TECHNICAL_SUMMARY.pdf) |
| Water-failure scorecard | [PLN-WTR-001.scorecard.json](results/water_plan_demo/PLN-WTR-001.scorecard.json) |
| Formatted assessment report | [PLN-WTR-001.report.html](results/water_plan_demo/PLN-WTR-001.report.html) |
| Calibration results | [cross_validation_summary.json](results/calibration/cross_validation_summary.json) and [individual predictions](results/calibration/cross_validation_predictions.jsonl) |
| Automated scoring and verdict tests | `tests/` and `pytest.ini` |

The unchanged `Challenge_02_Starter_Pack/` provides the rubric, plans, schemas and supporting records required to reproduce the assessment and tests. [Results documentation](results/README.md) explains the saved evaluation evidence. Download the repository and open [the report directory](results/index.html) locally to browse the HTML reports.

## Install and run with one command

**Prerequisite:** Windows with Python 3.11, 3.12 or 3.13 installed. Open PowerShell in the downloaded repository folder and run:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_demo.ps1
```

The command finds a supported Python installation, creates `.venv`, installs the pinned dependencies from `requirements.lock`, runs the supplied water-failure scenario, and opens its report. The first dependency installation needs an internet connection. Subsequent runs reuse the environment and saved model.

For a terminal-only run:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_demo.ps1 -NoOpen
```

If Python is installed outside the normal search locations, add `-Python "C:\path\to\python.exe"`.

## macOS or Linux

With Python 3.11, 3.12 or 3.13 available as `python3`, install and run the same scenario with:

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.lock && .venv/bin/python -m pda demo
```

The report is written to `results/water_plan_demo/PLN-WTR-001.report.html`; open it in a browser after the command finishes.

## Expected water-failure result

| Check | Expected result |
|---|---|
| Plan | `PLN-WTR-001`, version `0.9-review` |
| Reference marks through the scoring rules | **71.15**, domain 8 = **50**, **Conditional** |
| Model assessment | **74.63 / 100**, **Conditional** |
| Required corrections / review items | **7 conditions / 4 review flags** |
| Facility contradiction | Plan claims **2 intakes**; the supplied record shows **1** |
| Tanker capacity | Plan claims **42,000 m3/day**; cited inventory totals **31,500 m3/day** |
| Quotation validation | A deliberately fabricated quotation is rejected |
| Illustrative reviewer correction | Criterion 3.3 changes from 3 to 2; the recalculated total is **74.03** |

The reference calculation checks the rubric arithmetic using the supplied reference marks. The model assessment is a separate result and is not forced to reproduce those marks.

The live command also generates clearly labelled review examples, a transcript and run provenance. These are reproducible demonstration artifacts, not real reviewer approvals, and are excluded from the submitted snapshot. The submitted water-plan scorecard remains an unsigned automated assessment.

## Live demonstration sequence

1. Run the one-command demonstration and show the plan identity and reference calculation.
2. Show criterion 3.2: score 3, its trigger quotation, source section 3.1 and successful quotation verification.
3. In the report, use **Key checks** to show the intake contradiction and tanker capacity comparison.
4. Use **Required actions**, **Domain scores** and **All criteria** to explain the proposed verdict and supporting evidence.
5. Show the fabricated-quotation rejection and the explicitly labelled review example printed by the live command.
6. Explain that a real reviewer must confirm the findings, assign action owners and deadlines, and issue the final decision.

To assess another supplied plan:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_demo.ps1 -Plan PLN-HLT-004
```

Expected result: **69.47, Conditional, no automatic fails, 10 conditions**. Its files are written to `results/assessments/`, which is excluded from version control.

Plans available in the starter pack include `PLN-WTR-001`, `PLN-FLD-003`, `PLN-HLT-004`, `PLN-PWR-005` and `PLN-HEAT-002`. For plans supplied in multiple versions, specify the version:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_demo.ps1 -Plan PLN-HEAT-002 -Version 1.2
```

Additional plans must follow the supplied plan JSON schema. Place a new plan in `Challenge_02_Starter_Pack\plans\` and pass its plan ID to `-Plan`.

## Run the automated tests

After the setup command has completed:

```powershell
.\.venv\Scripts\python -m pytest -q
```

The suite contains **307 tests**, covering scoring and verdict rules, reference arithmetic, required-content checks, facility and inventory comparisons, quotation validation, reviewer changes and regression cases.

## Approach

1. Validate the supplied plan and supporting records against their JSON schemas.
2. Map each rubric criterion to relevant plan sections using headings and cross-references.
3. Check mandatory content, resource references and quantities, facility claims and language-number consistency with deterministic code.
4. Estimate criterion scores with ordinal logistic regression trained on the supplied expert marks.
5. Apply the versioned rubric's anchor limits, automatic-fail rules, domain weights and verdict rules.
6. Produce the JSON assessment and bilingual HTML report, retaining the source evidence and review history.

## Calibration and limitations

| Evaluation | Recorded result |
|---|---|
| Development validation: 7 plans, 308 marks; each plan excluded from its scoring model's training | Weighted kappa **0.873**; **82.5%** exact agreement; **100%** within one point |
| Total-score error | Mean absolute error **1.7 points** |
| Development verdict agreement | **7 of 7**, with no false pass |
| Automatic fails / planted defects / robustness checks | **2 of 2 / 11 of 11 / 210 of 210** |
| Later-model check on 6 held-back plans | Weighted kappa **0.899**; **5 of 6** verdicts correct; no false pass |

The sample is small. The water plan informed rule development, and earlier held-back findings influenced later versions, so a fresh independent evaluation requires new expert-marked plans. The model can over-score weaker plans; for example, the weakest held-back plan received 45.71 against the expert total of 34.37, although both verdicts were Refused.

The English text is assessed. Arabic is used to cross-check numbers, and Arabic interface labels await native-speaker review.

**Model-panel requirement:** this release uses one scoring model. The challenge requires at least two independent model families, and its official scorecard schema requires two judges. An organiser exception has not been confirmed. The scorecard records this limitation; it is not represented as an officially compliant two-model panel.

## Authorship and third-party material

Jesher Jebson led the design, implementation, integration, testing and documentation. Claude assisted with selected coding tasks. The author reviewed and integrated the assisted code, validated the results and takes responsibility for the submission.

The rubric, synthetic plans, schemas and supporting records are supplied by ADCMC. The implementation uses scikit-learn, NumPy, SciPy, jsonschema and their supporting open-source dependencies.
