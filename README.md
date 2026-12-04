# Evaluating the Evaluators: A Critical Analysis of Meta-Evaluation Metrics for LLM as Judges

Master's thesis · CY Tech, CY Cergy Paris Université · 2026
**Author:** Altamash Waseem
**Supervisors:** Gustavo Fleury Soares · Rachid Chelouah

---

## Overview

Large language models are now widely used to grade other AI-generated text ("LLM as a Judge"). But how do we know that the judge itself is any good, and can we trust the metrics we use to check it?

This project studies **eight meta-evaluation metrics** on **PersonaFinQA**, a benchmark of financial narratives written for a given creator and audience and scored by human experts on four dimensions:

| Code | Dimension |
| --- | --- |
| D1 | Data fidelity |
| D2 | Narrative coherence |
| D3 | Audience appropriateness |
| D4 | Creator-voice alignment |

PersonaFinQA is difficult to evaluate on: the human scores are concentrated at the top of the 1–5 scale, and the human experts often disagree with each other. This repository contains the judge scripts, their outputs, and the analysis code used to compute all metrics.

## Research questions

1. **RQ1.** Do the metrics rank judge systems in the same way, and where do they disagree?
2. **RQ2.** Can a constant ("dummy") judge that never reads the text beat real judges, and on which metrics?
3. **RQ3.** How do prompt design and the use of a jury of models change agreement with humans?
4. **RQ4.** Which metrics should be used to evaluate an LLM judge, and what must always be reported next to them?

## Experiment

**15 judge systems** were evaluated, combining three prompt designs with two single models and two three-model juries.

### Prompt designs

| Condition | Description | Matches source-paper condition |
| --- | --- | --- |
| 1 | Full decomposed rubric with sub-checks and a fixed scoring rule | `baseline` |
| 2 | Simple prompt asking for one score per dimension | `with_context` |
| 3 | The judge first writes its own rubric, then applies it | `auto_rubrics` |

### Judge models

- A Gemini-family model
- An open-weight model (`openai/gpt-oss-120b`) served through OpenRouter's Groq backend
- Juries of three independently queried models that do not see each other's output

All models are called through the **OpenRouter API**, with exponential back-off retries on rate-limit (429) and service-unavailable (502/503) errors. Every score is coerced to an integer on the 1–5 scale, or marked as missing.

## Metrics

| # | Metric | Role |
| --- | --- | --- |
| 1 | Mean Absolute Error (MAE) and bias | Secondary |
| 2 | Ordinal Krippendorff's Alpha | **Primary** |
| 3 | Fault-Detection AUC | Diagnostic |
| 4 | Pairwise Ordering Accuracy (POA) | **Primary** |
| 5 | Leniency Index | Diagnostic |
| 6 | Diagnostic Specificity | Diagnostic |
| 7 | Agreement Ratio (ratio to the human ceiling) | Conditional |
| 8 | Constant baselines (`const_5`, `const_4`, `const_optimal`) | Always required |

Fault-Detection AUC and Diagnostic Specificity need fault-injection labels, which are not present in the data used here, so for these two metrics the thesis relies on the results of the source paper.

### Design choices

- **Baselines on the same items.** Each constant baseline is scored on exactly the items its compared judge scored.
- **No imputation.** A missing or invalid judge score stays missing. The completion rate (scored / attempted) is reported for every system.
- **Per-dimension metrics.** Alpha and POA are computed within each dimension and then averaged, never pooled.
- **Bootstrap by source question.** Confidence intervals resample source questions, because narratives from the same question are not independent.
- **Reproducibility.** The fixed random seed is `20260902`.

## Key findings

- **MAE alone is misleading.** A dummy judge that always answers 5 had a lower MAE than every one of the 15 judge systems, while its Alpha is negative and its POA is exactly 0.500 (a coin flip).
- **Metrics disagree.** The Spearman correlation between the MAE ranking and the Alpha ranking is 0.30, and between MAE and POA it is −0.35. The judge with the lowest error is only 4th by Alpha and 10th by POA.
- **Pooled numbers hide per-dimension behaviour.** One jury judged narrative coherence well (Alpha 0.64–0.84) but scored data fidelity and creator voice 2.5–3 points too low.
- **Service failures can hide behind good-looking numbers.** The largest jury returned scores for only about 35% of its requests.
- **Recommendation:** report ordinal Krippendorff's Alpha and Pairwise Ordering Accuracy as the main metrics, always next to the constant baselines, the human agreement level and the completion rate.

> Most single-judge results rest on a small number of narratives, so they are reported as tendencies. Claims that need statistical weight rely on the full-scale results of the source paper (30 judge systems).

## Repository structure

```
.
├── judges/                 # Judge scripts (one per prompt condition / model / jury)
├── outputs/                # Saved raw judge outputs
├── metrics_analysis/
│   └── compute_metrics.py  # Computes all metrics from the saved outputs
├── data/                   # PersonaFinQA records used in the experiment
├── thesis/                 # LaTeX source and final PDF
└── README.md
```

## Getting started

### Requirements

- Python 3.10+
- An OpenRouter API key (only needed to re-run the judges)

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
```

Create a `.env` file in the project root (never commit it):

```
OPENROUTER_API_KEY=your_key_here
```

### Compute the metrics from saved outputs

```bash
python metrics_analysis/compute_metrics.py --folder outputs/<run-folder>
```

### Re-run a judge (optional)

```bash
python judges/<judge_script>.py
```

## Scope and attribution

- **From the source paper (PersonaFinQA meta-evaluation):** the benchmark and its personas, the rubric, the human scores, the fault-injection method, the human-agreement figures, and the full-scale comparison of 30 judge systems.
- **This thesis:** the review of the eight metrics, the judge scripts and their outputs, the alignment with human scores, the metric and baseline computation, the analysis of where the metrics disagree, and the recommended reporting protocol.

## Acknowledgements

Many thanks to my supervisors, **Gustavo Fleury Soares** and **Rachid Chelouah**, for their guidance and feedback throughout this project.

## Contact

**Altamash Waseem** · [LinkedIn](https://www.linkedin.com/in/<your-profile>)
