# Milestone 3 Task 3 — Risk Ranking Validation

**Author:** Kenneth Silvestre  
**Issue:** [#20 — Validate risk rankings](https://github.com/Break-Through-Tech/Accenture-1L-contract-review-challenge/issues/20)  
**Date:** December 2026  
**Configuration:** `advisor-proposal-v1` (provisional; not advisor-calibrated)

## Objective

Evaluate alignment between automated risk scores and the challenge advisor's independent clause ratings, using Spearman rank correlation, risk-bucket agreement and High-risk threshold sensitivity, as specified in the [Challenge Project Overview](../Challenge-Project-Overview.md).

## Dataset and methodology

The advisor rated 25 excerpts from 23 contracts in the official CUAD test split on a 1–5 scale. The targeted sample includes five examples each of one-sided termination, open-ended indemnification, uncapped liability, renewal without notice and ambiguous IP ownership.

| Rating | Proposed bucket | Count |
| --- | --- | ---: |
| 1–2 | Low | 8 |
| 3 | Medium | 9 |
| 4–5 | High | 8 |

All 25 excerpts were matched to original system findings in `outputs/teammate_evaluation/auto_triage_test.json` using contract ID, flag and exact evidence or evidence candidate. The existing scoring engine scored the selected finding independently of the advisor ratings and rationales. Other flags were marked outside the scope of this single-signal experiment, not verified absent. The test ratings were not used to tune weights or thresholds. The rating-to-bucket mapping is proposed and its advisor approval is not established.

## Quantitative results

| Metric | Result |
| --- | ---: |
| Total excerpts | 25 |
| Resolved examples | 19 |
| Coverage | 76% |
| Unresolved examples | 6 (24%) |
| Spearman rank correlation | 0.2648 |
| Bucket agreement | 47.37% (9/19) |
| Bucket disagreements | 10/19 |
| Matching buckets across all sampled excerpts | 9/25 (36%) |

The correlation indicates weak positive ranking alignment. Fewer than half of definitively scored examples matched the advisor's risk bucket. Correlation and agreement were calculated on the 19 resolved examples; the six unresolved cases were not assigned arbitrary numerical scores. Coverage is reported separately to make this exclusion explicit.

The results establish a preliminary baseline but do not demonstrate the strong agreement targeted by the challenge.

## Threshold sensitivity

The scoring engine was rerun at the following High-risk thresholds with all remaining settings unchanged.

| High threshold | Changed predictions vs. baseline | Flip rate |
| ---: | ---: | ---: |
| 55 | 0/25 | 0% |
| 60 | 0/25 | 0% |
| 65 | 0/25 | 0% |

No classifications changed within the tested range. This demonstrates local stability for this sample, not optimal threshold selection or general robustness. Equal weights produce a score of 25 for noncritical single-signal findings; confirmed uncapped liability receives a mandatory High-risk override that follows the threshold. Consequently, few scores are sensitive to the tested boundary. Unknown findings remain unresolved.

## Qualitative error analysis

The following observations compare existing advisor rationales with automated findings. They are potential error mechanisms, not independently confirmed legal conclusions.

| Example | Observation |
| --- | --- |
| M3-001 | The advisor identified unilateral termination exposure, supporting the automated flag. The scoring procedure's standard noncritical contribution may understate the advisor's severity judgment. |
| M3-019 | The advisor interpreted the excerpt as a force majeure extension, not automatic renewal. The automated renewal flag warrants contextual review. |
| M3-024 | The excerpt explicitly negates joint patent ownership. The automated ambiguous-IP finding warrants review for negation and context. |
| M3-018 | The advisor highlighted long renewal periods and inconsistent notice wording. Binary flags do not capture these differences in severity. |
| M3-015 | The advisor highlighted restricted remedies, while the targeted uncapped-liability finding remained unresolved. This may indicate risk outside the current flag taxonomy. |

## Limitations

- **Scope:** This experiment evaluates a single selected risk signal per excerpt using existing full-contract automated findings. It does not independently score all risks within each clause or establish overall contract-triage accuracy.
- **Provisional configuration:** Equal weights and fixed severities create tied scores and limit ranking discrimination. The configuration has not been calibrated on separately labeled development examples.
- **Selective coverage:** Resolved-only metrics may not represent harder, ambiguous findings; six examples remained unresolved.
- **Sampling:** The sample is small and targeted, containing asserted flags and uncertain candidates rather than randomly selected test clauses. It cannot estimate overall false-negative rates or support broad generalization. Two contracts contribute multiple excerpts.
- **Reference labels:** One advisor rated excerpt severity, while automated findings can use broader contract context. These ratings do not independently verify every risk flag or overall contract risk.
- **Sensitivity:** Mandatory overrides and tied scores reduce the ability of the threshold experiment to demonstrate meaningful boundary robustness.

## Recommendations

1. Calibrate risk weights and severity values using separate advisor-labeled development contracts; do not tune on this test sample.
2. Establish comprehensive clause-level assessment that evaluates all relevant signals while preserving uncertainty and distinguishing clause scores from contract triage.
3. Improve contextual handling of negation, exceptions, renewal terms and remedy limitations.
4. Audit unresolved and critical-override findings against surrounding contract context; preserve human-review safeguards.
5. Evaluate future revisions on a fresh independent sample with broader risk coverage, including system-negative cases.

## Conclusion

The provisional scoring procedure achieved a Spearman correlation of 0.2648 and 47.37% bucket agreement at 76% coverage. Predictions remained unchanged across High-risk thresholds 55–65. These findings highlight limited alignment with expert judgment and the need for further calibration and contextual assessment. The quantitative evaluation provides a useful preliminary baseline, but comprehensive clause-ranking validation and the strong-agreement target remain outstanding.

## Reproduction

- Notebook: `notebooks/milestone3_task3_validation.ipynb`
- Configuration: `config/risk_scoring.json`
- Pipeline findings: `outputs/teammate_evaluation/auto_triage_test.json`
- Evaluation outputs: `outputs/risk_validation/validation_metrics.json`, `clause_validation.csv`, `threshold_sensitivity.csv`
- The completed advisor workbook is a local input. Share it and excerpt-level results only if authorized.
