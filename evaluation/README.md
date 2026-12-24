# BMD-Agen evaluation

## Knowledge extraction results

We ran version 7 of the extraction prompts three times independently on the same 52 passages used for prompt refinement. Each repetition used `gpt-6.2-sol` and covered 50 reference branches and 10 routine-upkeep passages. Scores refer to the final cards after validation and review.

| Repetition | TP | FP | FN | Precision | Recall | F1 | Valid outputs | Upkeep false extractions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 49 | 1 | 1 | 98.00% | 98.00% | 98.00% | 52/52 | 0/10 |
| 2 | 49 | 1 | 1 | 98.00% | 98.00% | 98.00% | 52/52 | 0/10 |
| 3 | 50 | 0 | 0 | 100.00% | 100.00% | 100.00% | 52/52 | 0/10 |
| Overall | 148 | 2 | 2 | 98.67% | 98.67% | 98.67% | 156/156 | 0/30 |

The overall row reports total counts and mean percentages. Mean F1 was **98.67%** with a sample standard deviation of 1.15 percentage points. Of the 50 reference branches, 49 matched completely in all three repetitions. The evaluator rated one branch as a partial match twice and a complete match once.

## Question interpretation and decision card matching

Run `python evaluation/score.py` from the repository root with Python 3.11. The script uses the standard library and the released files. It recomputes the aggregate scores from the predictions, ranked candidates and condition judgments. It also checks for missing runs and verifies the per-run labels.

All card IDs in the references, recorded runs and answers refer to the [244-card graph used for evaluation](https://github.com/Li-xing1/BMD-Agen/blob/4d58f96a85bcf46cad1f083fb7ff9ba2a6b1726e/core/data/decision_graph.json).

The [80 Chinese questions](decision/questions.csv) describe 20 simulated field scenarios. Each scenario has four variants with the same engineering facts. The [scenario references](decision/references.json) list the expected fields, annotated site facts and public card IDs. Each question ran three times in independent sessions with `gpt-6.2-sol` at the provider's default temperature and `text-embedding-3-large`. The same scenarios informed development and testing.

| Variant | Format and wording | Field F1 | Strict EM | Hit@1 | Hit@5 | VCMR |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | Labeled fields, standard | 93.75% | 45/60 | 42/60 | 60/60 | 60/60 |
| B | Labeled fields, colloquial | 93.75% | 45/60 | 42/60 | 60/60 | 60/60 |
| C | Free prose, standard | 93.33% | 44/60 | 42/60 | 60/60 | 60/60 |
| D | Free prose, colloquial | 93.75% | 45/60 | 42/60 | 60/60 | 60/60 |
| All | Three repetitions | 93.65% | 179/240 | 168/240 | 240/240 | 240/240 |

The [240 run records](decision/results.json) preserve the normalized fields for each observation, candidate count, top five IDs and scores, and the basic judgments for retrieved reference and incompatible cards. The `facts` field contains the measurements or states used for scoring when annotated. The stored ranks preserve the experimental order. A fresh run sorts equal scores by public ID, so tied cards can exchange positions. In the recorded runs, 72 reference cards ranked second with the same score as the first card.

- **Field F1** pools the bridge type, component, material and defect in the first observation. Each field has one predicted and one reference value. The [vocabulary](../core/data/vocabulary.json) resolves registered aliases within a field. A narrower symptom can retrieve a card while still differing from its reference label.
- **Strict EM** requires exactly one observation and four correct fields. Five scenarios accounted for 60 discrepancies in defect specificity. One further run mapped cable force deviation to frequency deviation.
- **Hit@k** counts a reference card among the first *k* cards for the first observation. The target set is G for questions with explicit criteria and U for reference-only questions.
- **Valid card matching rate (VCMR)** requires a G card marked `matched` or, for reference-only questions, a U card marked `unknown` among the first five. U cards lack an encoded basic criterion. An N card marked `matched` in any observation invalidates the match. The offline checks evaluated all retrieved candidates. Of 120 annotated N instances, 108 entered the candidate pool and all 108 were marked `unmatched`. In S01, one source left the substrate unspecified.
- **Robust matching rate (RMR)** counts scenarios with valid matches for all four variants in the same repetition. All 20 qualified in each repetition. Four-variant strict EM was 75%, 75% and 70%, respectively. No scenario lost a valid match from A to D.

The [19 first-round answers](decision/answers.md) continued through applicability assessment and recommendation. VCMR measures retrieval and basic condition checks. These answers illustrate the additional judgments involved in selecting a repair.

### Trace a result

Look up V4-056 in the question file and S14 in the references. The observation describes a 26 mm scratch on a PE stay cable sheath. The first-round record links to the [decision graph](https://github.com/Li-xing1/BMD-Agen/blob/4d58f96a85bcf46cad1f083fb7ff9ba2a6b1726e/core/data/decision_graph.json) through its public card ID. The card explicitly covers scratching and gives no length threshold. The [answer](decision/answers.md#v4-056) distinguishes the measured length from the depth and penetration checks needed before repair.
