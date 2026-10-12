# StepGuard Revision Evidence Packet

This document groups the revised manuscript material by the reviewer concern it
addresses. Each category contains an advisor-ready explanation, the exact
manuscript sections and line ranges where the response appears, and the
associated figures or tables. Line numbers refer to the current local copy of
`stepguard_ictai.tex` and should also match an unchanged copy pasted into
Overleaf.

## At-a-glance summary

| Category | Reviewer concern | Main response |
|---|---|---|
| 1. Detector validity and calibration | The original evaluation relied on proxy outcomes and did not sufficiently justify detector weights or thresholds. | Added a labeled ProcessBench development/held-out protocol and true precision, recall, false-positive, F1, and localization measurements. |
| 2. Baselines, novelty, and efficiency | The study lacked a direct regeneration baseline and presented localized repair too strongly as novel and efficient. | Added StepCo/GLoRe positioning and a paired suffix-repair versus full-regeneration experiment with token, latency, and transition measurements. |
| 3. Acceptance-policy evidence | Detection, repair generation, and acceptance were conflated, and the judge claims were too strong for the observed transitions. | Defined four acceptance policies and replayed them on identical frozen candidates while reporting corrections, regressions, uncertainty, and risk reduction. |
| 4. Cross-model transfer | The evidence was concentrated on one model/provider. | Added shared-trace verifier comparisons and complete OpenAI, Gemini, and Mistral-family pipeline studies. |
| 5. Method clarity and reproducibility | Model roles, prompts, formulas, splits, controls, metrics, retries, and usage accounting were underspecified. | Reorganized the method and setup around five distinct studies with explicit contracts, formulas, execution controls, and metrics. |
| 6. Claim boundaries | Some claims about generality, efficiency, NLI value, answer improvement, and oracle behavior exceeded the evidence. | Rewrote the title, abstract, interpretation, limitations, and conclusion around narrower evidence-backed claims. |

---

## Category 1: Detector validity and calibration

### Reviewer concern

The original paper did not have ground-truth process labels for calculating
true detector precision, recall, false-positive behavior, and error-localization
accuracy. The detector weights and intervention threshold also required a
stronger empirical justification.

### How the revised paper responds

We evaluate the detector on human-annotated ProcessBench GSM8K reasoning
traces. One hundred labeled development traces are used to compare detector
rules and thresholds. The selected configuration is then frozen and evaluated
once on 300 separate held-out traces. This separates configuration selection
from final measurement and replaces proxy-only evaluation with direct
process-error labels.

The selected detector uses the LLM verifier alone at threshold 0.05. On the
held-out set it improves ProcessBench F1 from 0.620 to 0.673, exact trace-label
accuracy from 66.7% to 73.3%, and precision from 84.5% to 95.6%, while reducing
the trace false-positive rate from 13.8% to 3.4%. Recall remains comparable.
The result indicates that the useful signal in this experiment comes primarily
from the LLM verifier; adding RoBERTa-NLI at weight 0.25 increases false alarms
without improving recall.

### Manuscript locations

| Section | Lines | Material included |
|---|---:|---|
| Introduction | 80–160 | Introduces the labeled protocol and previews the main held-out result. |
| Process-Level Detection | 448–473 | Defines the LLM-verifier and RoBERTa-NLI signals. |
| Risk Scoring and Error Localization | 474–698 | Defines the detector formulas, threshold, intervention point, and score limitations. |
| Datasets and Partitions | 877–902 | Describes ProcessBench labels and the development/held-out split. |
| Detector Selection Protocol | 935–953 | Explains development-set selection and freezing before held-out evaluation. |
| Metrics and Statistical Analysis | 980–1013 | Defines precision, recall, false-positive rate, ProcessBench F1, and localization. |
| Ground-Truth Detector Validation | 1022–1102 | Reports the complete held-out detector results and interpretation. |
| Limitations and Scope | 1341–1352 | Limits the ground-truth claim to ProcessBench GSM8K-style traces. |

### Table: Held-out ProcessBench detector results

This is Table `tab:processbench-heldout` in manuscript lines 1031–1086.

| Metric | Weighted reference | Verifier-only selected | Paired change |
|---|---:|---:|---:|
| Official ProcessBench F1 | 0.620 [0.549, 0.682] | **0.673 [0.603, 0.735]** | **+0.0528 [0.0161, 0.0907]** |
| Exact trace-label accuracy | 66.7% [61.7, 71.3] | **73.3% [69.0, 77.7]** | **+6.7 pp [3.3, 10.0]** |
| First-error localization | 48.4% [40.6, 56.1] | 51.6% [43.9, 59.4] | +3.2 pp [-0.6, 7.7] |
| Correct-trace accuracy | 86.2% [80.7, 91.7] | **96.6% [93.1, 99.3]** | **+10.3 pp [5.5, 15.9]** |
| Trace precision | 84.5% [79.2, 90.0] | **95.6% [91.8, 99.1]** | **+11.1 pp [5.7, 16.3]** |
| Trace recall | 70.3% [63.2, 77.4] | 69.7% [62.6, 76.8] | -0.6 pp [-4.5, 3.2] |
| Trace false-positive rate | 13.8% [8.3, 19.3] | **3.4% [0.7, 6.9]** | **-10.3 pp [-15.9, -5.5]** |
| Evaluable-step F1 | 0.606 [0.543, 0.669] | **0.683 [0.623, 0.742]** | **+0.0772 [0.0411, 0.1146]** |

All intervals are 95% stratified bootstrap intervals from 10,000 paired
resamples.

### Exact concluding interpretation from the paper

> In raw counts, the selected detector reduces false alarms on the 145 correct
> traces from 20 to 5 while detecting 108 of 155 erroneous traces, compared
> with 109 for the weighted reference. Exact first-error localizations increase
> from 75 to 80, and exact predictions over all traces increase from 200 to
> 220. Thus, the improvement primarily reflects higher precision and
> correct-trace preservation rather than higher error-trace recall.
>
> The useful detector signal in this setting comes predominantly from the LLM
> verifier. Adding the RoBERTa-NLI contradiction score at weight 0.25 increases
> false positives without improving recall. This does not show that NLI is
> universally unhelpful; it shows that generic NLI contradiction scores are not
> reliable mathematical-error evidence at the evaluated operating point.
> Moreover, the selected scores are discriminative operating values, not
> well-calibrated probabilities.

---

## Category 2: Baselines, novelty, and efficiency

### Reviewer concern

The original evaluation did not directly compare targeted suffix repair with
complete trace regeneration. The novelty and computational-efficiency claims
for suffix repair were therefore too strong, and closely related systems such
as GLoRe and StepCo required clearer discussion.

### How the revised paper responds

The Related Work section now states that suffix-level regeneration is not
independently novel. StepGuard is positioned around the integration of
externally evaluated error localization, candidate generation and rescoring,
and regression-aware acceptance. GLoRe and StepCo are discussed as close
localized-refinement systems, and a controlled StepCo reproduction is
explicitly deferred rather than implied to have been completed.

We also add a direct comparison between suffix repair and complete trace
regeneration using the same original traces, intervention triggers, candidate
budgets, rescoring pipeline, and acceptance policy. Contrary to the original
efficiency intuition, full regeneration uses fewer generation tokens on both
datasets. Suffix repair remains a localized intervention mechanism, but the
paper no longer presents it as inherently cheaper.

### Manuscript locations

| Section | Lines | Material included |
|---|---:|---|
| Related Work | 162–201 | Positions StepGuard against GLoRe, StepCo, and other correction systems. |
| Proposed Framework | 203–426 | Defines the contribution as an integrated detection–generation–acceptance pipeline. |
| Candidate Generation and Frozen Candidate Pools | 699–728 | Defines suffix repair and complete trace regeneration. |
| Frozen Downstream Comparisons | 954–979 | Defines the controlled shared-candidate comparison. |
| Suffix Repair versus Complete Regeneration | 1159–1210 | Reports accuracy, transition, token, and latency evidence. |
| Limitations and Scope | 1373–1380 | States that the full-regeneration baseline is not a StepCo reproduction. |

### Figure: Revised StepGuard architecture

Figure `fig:stepguard-framework` appears in lines 230–424. It was revised to:

- separate process-level detection from repair-candidate generation;
- show candidate rescoring and regression-aware acceptance;
- replace suffix-repair-only framing with a candidate generator that supports
  both suffix repair and complete regeneration; and
- remove the unevaluated evidence-alignment component.

Caption from lines 417–423:

> Overview of the StepGuard framework. A structured reasoning trace is
> evaluated using an LLM verifier and local contradiction model. The resulting
> step-level scores determine whether and where intervention is attempted. A
> candidate is generated through suffix repair or complete regeneration,
> rescored, and evaluated using one of four acceptance policies. The feedback
> path represents iterative candidate generation and rescoring.

### Figure: Targeted suffix repair

Figure `fig:targeted-suffix-repair` appears in lines 526–697. Its revised
caption at lines 691–695 avoids calling the retained prefix “verified”:

> Illustration of targeted suffix repair. The prefix preceding the earliest
> flagged step is retained, while the flagged step and subsequent reasoning are
> regenerated. The retained prefix has not been proven correct; it is simply
> the portion not selected for intervention by the detector.

### Table: Suffix repair versus complete regeneration

This is Table `tab:repair-scope` in lines 1168–1194.

| Dataset | Candidate mode | Original | Final | Wrong→Correct | Correct→Wrong | Accepted/attempted | Generation tokens | Pipeline tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| StrategyQA | Suffix | 79.0% | 79.0% | 0 | 0 | 21/44 | 12,674 | 45,130 |
| StrategyQA | Full | 79.0% | 78.5% | 0 | 1 | 25/44 | 9,309 | 41,608 |
| GSM8K | Suffix | 99.0% | 99.0% | 0 | 0 | 8/16 | 5,325 | 17,924 |
| GSM8K | Full | 99.0% | 99.0% | 0 | 0 | 12/16 | 4,115 | 18,291 |

### Exact concluding interpretation from the paper

> Contrary to a simple efficiency argument for localized repair, complete
> regeneration uses 26.6% fewer generation tokens on StrategyQA and 22.7% fewer
> on GSM8K. The retained prefix and more detailed repair instructions increase
> suffix-repair input length enough to outweigh its smaller generated suffix.
> End-to-end behavior is task-dependent: full regeneration uses 7.8% fewer
> measured pipeline tokens on StrategyQA but 2.0% more on GSM8K because more
> candidates proceed to acceptance judging.

---

## Category 3: Acceptance-policy and regression evidence

### Reviewer concern

The earlier presentation did not sufficiently separate detector triggering
from repair acceptance. It also described the judge policy too favorably given
the small number of final-answer transitions.

### How the revised paper responds

The framework now treats candidate acceptance as a separate decision after
detection, repair generation, and candidate rescoring. Four policies are
defined: Risk-Only, Strict Judge, Updated Judge, and an explicitly
non-deployable Oracle Guard. The comparison uses frozen candidate pools so
every policy sees the same original traces, proposed repairs, detector scores,
and stored judge outputs.

The results show a safety–utility tradeoff. Risk-Only is the most permissive
and produces one correction but four regressions across 300 traces. Updated
Judge accepts 29 risk-reducing repairs without producing a correction or a
regression. Strict Judge rejects every proposal. Updated Judge therefore has
the safest observed profile in these pools, but it also blocks the only
available correction and is not presented as universally optimal.

### Manuscript locations

| Section | Lines | Material included |
|---|---:|---|
| Candidate Generation and Frozen Candidate Pools | 699–728 | Explains construction and replay of shared candidates. |
| Regression-Aware Repair Acceptance | 729–823 | Defines the four policies and their exact gates. |
| Frozen Downstream Comparisons | 954–979 | Explains offline replay without new model sampling. |
| Metrics and Statistical Analysis | 980–1013 | Defines corrections, regressions, risk reduction, and paired uncertainty. |
| Acceptance-Policy Tradeoffs | 1103–1158 | Reports the complete policy comparison. |
| Limitations and Scope | 1353–1361 | Acknowledges sparse transitions and one candidate sample per trigger. |

### Table: Acceptance-policy definitions

This is Table `tab:acceptance_policies` in lines 756–791.

| Policy | Uses gold labels? | Acceptance condition | Intended role |
|---|---|---|---|
| Risk-Only | No | Candidate risk does not exceed current risk | Permissive baseline |
| Strict Judge | No | Risk gate, support gate, regression gate, and explicit judge preference | Conservative baseline |
| Updated Judge | No | Risk gate, support gate, and regression gate | Deployable guard |
| Oracle Guard | Yes | Risk gate and rejection of gold correct-to-wrong changes | Diagnostic only |

### Table: Acceptance-policy replay results

This is Table `tab:acceptance-results` in lines 1111–1144.

| Dataset | Policy | Original accuracy | Final accuracy | Wrong→Correct | Correct→Wrong | Accepted/attempted | Mean risk reduction |
|---|---|---:|---:|---:|---:|---:|---:|
| StrategyQA | Risk-Only | 79.0% | 78.0% | 1 | 3 | 26/44 | 0.0082 |
| StrategyQA | Strict Judge | 79.0% | 79.0% | 0 | 0 | 0/44 | 0.0000 |
| StrategyQA | Updated Judge | 79.0% | 79.0% | 0 | 0 | 21/44 | 0.0075 |
| StrategyQA | Oracle | 79.0% | 79.5% | 1 | 0 | 23/44 | 0.0076 |
| GSM8K | Risk-Only | 99.0% | 98.0% | 0 | 1 | 9/16 | 0.0018 |
| GSM8K | Strict Judge | 99.0% | 99.0% | 0 | 0 | 0/16 | 0.0000 |
| GSM8K | Updated Judge | 99.0% | 99.0% | 0 | 0 | 8/16 | 0.0009 |
| GSM8K | Oracle | 99.0% | 99.0% | 0 | 0 | 8/16 | 0.0009 |

### Exact concluding interpretation from the paper

> Instead, the policies expose a safety–utility tradeoff. Strict Judge avoids
> regressions by rejecting every candidate, but consequently achieves no
> measured risk reduction. Updated Judge occupies a less conservative
> operating point, accepting risk-reducing candidates while preserving final
> correctness in these pools. However, it also rejects the only available
> final correction. Its result is therefore evidence of the best observed
> safety profile in this sample, not evidence that its judge is universally
> accurate or optimally calibrated.

---

## Category 4: Cross-model and cross-provider transfer

### Reviewer concern

The original evaluation was concentrated on a single provider, leaving the
portability of the framework and the model dependence of its components
unclear.

### How the revised paper responds

The implementation and paper now cover OpenAI, Gemini, and Mistral-family
providers. In a full-provider run, the hosted model performs generation,
step verification, repair generation, and acceptance judging; RoBERTa-NLI
remains local.

The cross-verifier study compares all three verifier families on the same 100
labeled ProcessBench development traces. OpenAI provides the strongest overall
balance, Gemini behaves most conservatively, and Ministral behaves most
aggressively. A separate 40-record end-to-end study per provider demonstrates
that the entire pipeline operates across all three providers while revealing
different proposal volumes and judge behavior. The sample is explicitly
described as exploratory and is not used to rank overall model quality.

### Manuscript locations

| Section | Lines | Material included |
|---|---:|---|
| Reasoning Generation | 427–447 | Defines the provider-independent interfaces and local NLI role. |
| Models and Prompt Contracts | 903–934 | Documents provider roles and structured-output validation. |
| Cross-Verifier ProcessBench Study | 1211–1254 | Reports shared-trace verifier behavior. |
| Full-Provider Transfer | 1255–1322 | Reports end-to-end accuracy, transitions, usage, retries, failures, and latency. |
| Limitations and Scope | 1362–1372 | Limits the study to exploratory transfer rather than provider ranking. |

### Table: Cross-verifier ProcessBench comparison

This is Table `tab:cross-verifier` in lines 1217–1240.

| Metric | OpenAI | Gemini | Ministral |
|---|---:|---:|---:|
| Selected threshold | 0.05 | 0.20 | 0.20 |
| Official ProcessBench F1 | **0.699** | 0.679 | 0.613 |
| Exact error localization | **55.8%** | 51.9% | 50.0% |
| Correct-trace accuracy | 93.8% | **97.9%** | 79.2% |
| Exact-label accuracy | **74.0%** | **74.0%** | 64.0% |
| Trace precision | 92.7% | **97.1%** | 81.1% |
| Trace recall | 73.1% | 65.4% | **82.7%** |
| Trace false-positive rate | 6.3% | **2.1%** | 20.8% |
| Evaluable-step F1 | **0.680** | 0.659 | 0.593 |

Threshold selection and measurement use the same development data, so these
figures characterize operating behavior rather than held-out provider
rankings.

### Table: End-to-end provider accuracy

This is Table `tab:provider-transfer` in lines 1262–1280.

| Provider | Original | Risk-Only | Strict Judge | Updated Judge | Oracle |
|---|---:|---:|---:|---:|---:|
| OpenAI | 34/40 | **35/40** | 34/40 | 34/40 | **35/40** |
| Mistral | 35/40 | 35/40 | 35/40 | 35/40 | **36/40** |
| Gemini | 34/40 | 34/40 | 34/40 | 34/40 | 34/40 |

### Table: Provider usage and reliability

This is Table `tab:provider-operations` in lines 1295–1313.

| Provider | Logical calls | Tokens | Retries | HTTP 429 | Other failed attempts | Wall time (s) | Rate-limit wait (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| OpenAI | 119 | 39,920 | 0 | 0 | 0 | 187.1 | 0.0 |
| Mistral | 193 | 70,207 | 0 | 0 | 0 | 1,175.0 | 909.9 |
| Gemini | 172 | 69,436 | 3 | 0 | 3 | 3,527.7 | 2,960.8 |

Gemini's three failed attempts were HTTP 503 responses recovered by retries.
The paper also explains that the large wall-time differences are dominated by
configured rate-limit waiting and should not be interpreted as intrinsic model
speed.

---

## Category 5: Method clarity and reproducibility

### Reviewer concern

The earlier paper did not clearly specify the roles of each model, the exact
risk and acceptance formulas, dataset partitions, prompt-output contracts,
candidate controls, checkpointing, retries, token accounting, or statistical
procedures.

### How the revised paper responds

The method now explicitly separates five experimental questions: detector
validity, acceptance-policy behavior, repair scope, verifier transfer, and
full-provider transfer. The framework sections define the structured trace,
the one-judgment-per-step verifier contract, the local NLI signal, the scoring
rules, intervention threshold, candidate modes, and acceptance gates. The
experimental setup then specifies the data partitions, model roles, schema
validation, frozen candidate pools, checkpointing, retries, failure counts,
token accounting, latency measurement, and paired statistical procedures.

### Manuscript locations

| Section | Lines | Material included |
|---|---:|---|
| Proposed Framework | 203–426 | Revised architecture and separation of framework decisions. |
| Reasoning Generation | 427–447 | Structured trace and task-profile contract. |
| Process-Level Detection | 448–473 | Verifier and NLI roles plus output alignment validation. |
| Risk Scoring and Error Localization | 474–698 | Exact scoring and intervention formulas. |
| Candidate Generation and Frozen Candidate Pools | 699–728 | Candidate modes and path-dependent replay. |
| Regression-Aware Repair Acceptance | 729–823 | Exact acceptance gates and policy roles. |
| Experimental Setup | 824–876 | Five-study organization and study-design table. |
| Datasets and Partitions | 877–902 | Dataset splits and record counts. |
| Models and Prompt Contracts | 903–934 | Model roles, prompts, schema validation, retries, and checkpointing. |
| Detector Selection Protocol | 935–953 | Configuration selection and freezing. |
| Frozen Downstream Comparisons | 954–979 | Controlled policy and repair-scope comparisons. |
| Metrics and Statistical Analysis | 980–1013 | Metrics and uncertainty procedures. |

### Table: Evaluation-study design

This is Table `tab:study-design` in lines 832–875.

| Study | Data | Records | Primary question |
|---|---|---:|---|
| Detector validation | ProcessBench GSM8K | 100 development + 300 held-out | Can the detector identify erroneous traces and localize the first erroneous step against human annotations? |
| Acceptance-policy replay | StrategyQA + GSM8K | 200 + 100 | How do four policies trade correction opportunities, regressions, and measured risk on identical frozen candidates? |
| Repair-scope comparison | StrategyQA + GSM8K | 200 + 100 | How does suffix repair compare with complete regeneration under identical intervention triggers and one-shot generation? |
| Cross-verifier comparison | ProcessBench GSM8K development | 100 per verifier | How do OpenAI, Gemini, and Ministral differ under a shared prompt and verifier-only detector? |
| Full-provider transfer | StrategyQA + GSM8K | 20 + 20 per provider | Does the complete pipeline operate across OpenAI, Mistral, and Gemini, and how does provider choice change its behavior? |

### Figure support

The revised StepGuard architecture is Figure `fig:stepguard-framework`, lines
230–424. It visually separates generation, process-level detection, risk
scoring, candidate generation, candidate rescoring, and acceptance. Figure
`fig:targeted-suffix-repair`, lines 526–697, separately illustrates which
portion of a trace is retained and which portion is regenerated.

---

## Category 6: Claim boundaries and limitations

### Reviewer concern

Some original statements suggested broader generality, greater efficiency,
stronger NLI value, and more reliable answer improvement than the available
evidence supported.

### How the revised paper responds

The revised title and introduction frame the contribution around process-level
detection and regression-aware acceptance rather than presenting suffix repair
as independently novel. The abstract includes negative findings, including the
suffix-efficiency result and the correction–regression tradeoff. The Overall
Interpretation section separates the three supported conclusions from the
remaining evidence gaps. A new Limitations and Scope section documents the
absence of native and StrategyQA process annotations, sparse answer
transitions, GSM8K saturation, one-shot candidate sampling, historical
detector settings in preserved pools, small transfer samples, incomplete model
pinning in historical artifacts, and the lack of a controlled StepCo
reproduction.

### Manuscript locations

| Section | Lines | Material included |
|---|---:|---|
| Title | 34 | Reframes the work around error detection and regression-aware repair. |
| Abstract | 42–72 | Includes positive, negative, and qualified findings. |
| Introduction | 80–160 | Narrows the contribution and separates the three framework decisions. |
| Related Work | 162–201 | Acknowledges close localized-repair precedents. |
| Overall Interpretation | 1323–1340 | States the supported conclusions and remaining gaps. |
| Limitations and Scope | 1341–1380 | Collects the principal validity and generalization limits. |
| Conclusion | 1381–1419 | Avoids universal accuracy or efficiency claims and prioritizes next steps. |

### Exact Overall Interpretation from the paper

> The studies support three bounded conclusions. First, StepGuard's LLM
> verifier provides measurable process-error signal on held-out, labeled
> GSM8K-style traces, while the evaluated NLI weighting increases false
> positives. Second, regression-aware acceptance can prevent observed harmful
> answer changes, but the same conservatism can block genuine corrections.
> Third, localized suffix repair and provider transfer are operational
> mechanisms rather than guarantees of accuracy or efficiency.
>
> The remaining evidence gaps are consequential. Process-level validity has
> not yet been established for native StepGuard or StrategyQA traces; the
> downstream candidate pools contain very few answer transitions; GSM8K is
> nearly saturated; and the provider-transfer subsets are exploratory. A
> direct controlled comparison with StepCo is also not included. These
> limitations constrain the paper's claims to detector validity in the
> evaluated mathematical setting and descriptive downstream safety and
> transfer behavior.

### Main limitations now stated explicitly

- Ground-truth process validation currently covers external ProcessBench
  GSM8K traces, not native StepGuard or StrategyQA traces.
- ProcessBench labels the first erroneous step rather than every later step.
- Risk values are operating scores rather than calibrated probabilities.
- Final-answer transitions are sparse, particularly because GSM8K begins near
  saturation.
- Each trigger has one frozen candidate sample, so generation variance across
  repeated seeds is not measured.
- The newly selected ProcessBench detector was not retroactively applied to
  historical candidate pools.
- The cross-provider studies are exploratory and do not establish provider
  rankings.
- The full-regeneration baseline does not replace a controlled StepCo
  reproduction.
- The judge guard blocks observed regressions but also blocks the only observed
  correction.

### Future work stated in the conclusion

1. Annotate native StepGuard and StrategyQA traces.
2. Conduct a controlled StepCo reproduction.
3. Evaluate larger and harder samples with repeated generation seeds.
4. Improve acceptance-judge calibration.
5. Extend the frozen ProcessBench protocol to MATH, OlympiadBench, and
   OmniMath.

---

## New references added to support the revisions

| Reference | Manuscript line | Purpose |
|---|---:|---|
| Tyen et al., “LLMs Cannot Find Reasoning Errors, but Can Correct Them Given the Error Location” | 1438 | Supports separating error localization from correction. |
| Havrilla et al., GLoRe | 1444 | Provides a close global/local refinement comparison. |
| Wu et al., StepCo | 1451 | Provides a close stepwise verification-and-correction comparison. |

## Work deliberately deferred

- Controlled StepCo reproduction.
- Manual process annotation of native StepGuard and StrategyQA traces.
- Larger and harder downstream samples with repeated seeds.
- Held-out cross-verifier comparison for Gemini and Ministral.
- ProcessBench transfer to MATH, OlympiadBench, and OmniMath.
- Final archival code and data release information.
