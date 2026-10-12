# StepGuard Paper Revision Inventory

This document maps every substantive change in the local revised manuscript to
the concern it addresses. The revised source is `stepguard_ictai.tex`. Line
numbers below refer to the current local copy and may move slightly after final
formatting in Overleaf.

## One-page advisor summary

| Category | Main concern | What the revised paper adds | Main evidence |
|---|---|---|---|
| 1. Detector validity and calibration | The original study used proxy outcomes rather than ground-truth process labels; detector weights and threshold were weakly justified. | A frozen ProcessBench development/held-out protocol, true precision/recall/FPR/localization metrics, and a development-selected detector. | On 300 held-out traces, ProcessBench F1 improves from 0.620 to 0.673, exact-label accuracy from 66.7% to 73.3%, precision from 84.5% to 95.6%, and FPR from 13.8% to 3.4%. |
| 2. Baselines, novelty, and efficiency | No complete-regeneration baseline; suffix repair was framed too strongly as novel and efficient; StepCo was not discussed. | Direct suffix-versus-full-regeneration experiments, token/latency measurements, and explicit related-work positioning against GLoRe and StepCo. | Full regeneration uses fewer generation tokens on both datasets. Suffix repair preserves 79.0% StrategyQA accuracy while full regeneration produces one regression and ends at 78.5%; the one-record difference is not significant. |
| 3. Acceptance-policy evidence | The judge policy was described as best despite few transitions, and detector triggering was conflated with acceptance. | Frozen candidate pools, offline replay of four policies, exact policy definitions, transition counts, and paired bootstrap intervals. | Risk-Only produces one correction and four regressions across 300 traces. Updated Judge accepts 29 repairs with no answer transition, but also blocks the only correction. |
| 4. Cross-model transfer | The framework was evaluated primarily with one provider. | OpenAI, Gemini, and Mistral-family provider support; a shared ProcessBench verifier comparison; and an end-to-end three-provider transfer study. | OpenAI is most balanced on the shared ProcessBench development set, Gemini most conservative, and Ministral most recall-oriented. All three full pipelines complete, but their proposal and judge behavior differs. |
| 5. Method clarity and reproducibility | Model roles, prompt contracts, thresholds, metrics, and execution controls were underspecified. | Exact risk formulas, acceptance gates, model roles, prompt-output contracts, dataset splits, frozen artifacts, checkpointing, retries, token accounting, and statistical procedures. | The paper now separates detector validation, candidate generation, acceptance, repair scope, and provider transfer into five distinct studies. |
| 6. Claim boundaries | Several original statements overstated generality, efficiency, NLI value, oracle status, and answer improvement. | A dedicated Limitations and Scope section and a rewritten conclusion with bounded claims. | The paper explicitly states that StrategyQA/native process annotation, a controlled StepCo reproduction, larger/harder samples, and repeated seeds remain future work. |

## Complete section-by-section inventory

### Title — line 34

Updated from a title centered on “targeted repair of risky reasoning” to:

> StepGuard: Process-Level Error Detection and Regression-Aware Repair of LLM Reasoning

This better reflects the three evaluated components: detection, candidate
generation, and acceptance. It also avoids presenting suffix repair as the
primary novelty.


**Exact revised LaTeX**

```latex
\title{StepGuard: Process-Level Error Detection and Regression-Aware Repair of LLM Reasoning}
```

### Abstract — lines 42–72

Completely rewritten. It now includes:

- the separation of detection, repair generation, and acceptance;
- the 100-development/300-held-out ProcessBench protocol;
- held-out ProcessBench F1, precision, and false-positive rate;
- the observed acceptance-policy correction/regression tradeoff;
- the negative efficiency result for suffix repair;
- exploratory OpenAI/Gemini/Mistral-family transfer; and
- the conclusion that risk reduction alone is not evidence of answer
  improvement.

Categories addressed: 1, 2, 3, 4, and 6.


**Exact revised LaTeX**

```latex
\begin{abstract}
Large language models can produce plausible final answers from reasoning traces
that contain unsupported or incorrect intermediate steps. This paper presents
StepGuard, an inference-time framework that separates process-level error
detection, localized reasoning repair, and regression-aware repair acceptance.
StepGuard scores individual reasoning steps, identifies the earliest suspected
error, generates repair candidates from that point, and accepts a candidate
only when it satisfies a configurable risk and answer-preservation policy.

We evaluate the detector against human-annotated ProcessBench traces using 100
GSM8K development examples for configuration selection and 300 untouched
examples for held-out evaluation. A development-selected verifier-only detector
achieves a ProcessBench F1 score of 0.673, 95.6\% error-detection precision, and
a 3.4\% false-positive rate on the held-out set, improving over the evaluated
verifier--NLI weighting while maintaining comparable recall. On frozen repair
candidate pools containing 200 StrategyQA and 100 GSM8K traces, risk-only
acceptance produces one wrong-to-correct transition but four correct-to-wrong
regressions. A regression-aware judge accepts 29 risk-reducing repairs without
changing any final-answer correctness, demonstrating a safer but more
conservative operating point.

A paired comparison with complete trace regeneration shows that localized
suffix repair is not inherently more token-efficient: complete regeneration
uses fewer generation tokens on both evaluated datasets. Exploratory
experiments with OpenAI, Gemini, and Mistral-family models further demonstrate
that the architecture transfers across providers, although precision, recall,
localization, and acceptance behavior remain model-dependent. These results
support treating detection, repair generation, and acceptance as separate
evaluation problems and show that measured risk reduction alone is
insufficient evidence of improved answer correctness.
\end{abstract}
```

### Introduction — lines 80–160

Completely rewritten to frame the problem around three distinct questions:

1. Can a detector identify and localize an error?
2. Can a generated repair improve the trace?
3. Can an acceptance policy prevent a harmful replacement?

The introduction now previews all completed studies, reports the principal
ProcessBench result, acknowledges the suffix-repair efficiency result, and
states that the framework contribution is integration and evaluation rather
than invention of suffix regeneration.

Categories addressed: 1–6.


**Exact revised LaTeX**

```latex
\section{Introduction}

Large language models (LLMs) increasingly use multi-step reasoning to solve
mathematical, factual, and decision-making problems. Although intermediate
reasoning can improve final-answer accuracy, it also creates an additional
failure surface: a trace may contain an unsupported assumption, invalid
transition, or inconsistent computation even when its final answer appears
plausible or is accidentally correct
\cite{huang2025hallucination,lightman2023verify,zheng2025processbench}.
Final-answer evaluation alone therefore cannot establish whether the reasoning
process is reliable.

Process-level intervention introduces two distinct challenges. First, a system
must identify where a reasoning trace first becomes unreliable. This is
difficult because an early error may propagate through otherwise coherent
downstream steps, while a valid step may add information that is not directly
entailed by its immediate predecessors. Second, a proposed correction must be
evaluated before it replaces the original trace. Self-correction can lower a
model-defined risk score while changing a previously correct answer into an
incorrect one. Effective reasoning repair must consequently distinguish
detection from intervention and intervention from acceptance.

We present StepGuard, a modular inference-time framework that separates these
decisions. StepGuard assigns a risk score to each reasoning step, identifies
the earliest step exceeding an intervention threshold, generates a candidate
continuation, rescores that candidate, and applies a regression-aware
acceptance policy. Its localized candidate generator can preserve the
lower-risk prefix and regenerate the remaining suffix; the framework also
supports complete trace regeneration as a direct baseline. The central
contribution is not suffix regeneration by itself, but the integration of
process-level detection, candidate-level rescoring, and explicit protection
against harmful answer regressions.

We evaluate StepGuard through four complementary studies. First, we directly
validate the detector using ProcessBench GSM8K traces labeled with the earliest
erroneous step or as fully correct \cite{zheng2025processbench}. Detector
settings are selected on 100 labeled development traces and evaluated once on
300 separate held-out traces. Second, we compare targeted suffix repair with
complete trace regeneration under identical intervention triggers and
candidate budgets. Third, we replay multiple acceptance policies on frozen
candidate pools so that every policy receives the same original traces,
repaired candidates, detector scores, and stored judge outputs. Finally, we
conduct exploratory transfer studies with OpenAI, Gemini, and Mistral-family
verifiers while retaining the same StepGuard architecture.

The labeled evaluation provides direct evidence about detector behavior. On the
300-trace ProcessBench held-out partition, a development-selected verifier-only
configuration achieves an official ProcessBench F1 of 0.673, compared with
0.620 for the weighted verifier-plus-NLI baseline, while reducing the trace
false-positive rate from 13.8\% to 3.4\%. The direct regeneration comparison
also shows that suffix repair is not inherently more token-efficient: complete
regeneration uses fewer generation tokens in both evaluated datasets, although
end-to-end pipeline costs depend on which candidates reach acceptance judging.
Across frozen StrategyQA and GSM8K candidate pools, regression-aware acceptance
prevents the correct-to-wrong transitions observed under risk-only acceptance,
but also suppresses the only observed correction. These results support a
safety--utility interpretation rather than a claim that one acceptance policy
is universally optimal.

The primary contributions of this work are:

\begin{itemize}
    \item We introduce StepGuard, an inference-time framework that separates
    process-error detection, candidate generation, candidate rescoring, and
    regression-aware acceptance.

    \item We provide direct ground-truth validation on ProcessBench using a
    frozen development/held-out protocol, establishing detector precision,
    recall, false-positive behavior, and earliest-error localization rather
    than relying on final-answer proxy labels.

    \item We evaluate regression-aware acceptance on frozen candidate pools
    and compare targeted suffix repair with complete trace regeneration while
    reporting answer transitions, uncertainty, token usage, latency, retries,
    and failures.

    \item We demonstrate exploratory transfer across OpenAI, Gemini, and
    Mistral-family verifiers, showing that the architecture transfers across
    providers while its precision--recall, localization, and acceptance
    behavior remains model-dependent.
\end{itemize}
```

### Related Work — lines 162–201 (new section)

Added a previously missing Related Work section covering:

- Self-Refine, Reflexion, CRITIC, and Chain-of-Verification;
- process supervision and ProcessBench;
- Tyen et al. on the distinction between finding and correcting errors;
- GLoRe’s global/local refinement framework; and
- StepCo’s process-supervised stepwise correction.

The section explicitly says that StepGuard does not claim suffix regeneration
as independently novel and identifies controlled StepCo reproduction as future
work.

Categories addressed: 2 and 6.


**Exact revised LaTeX**

```latex
\section{Related Work}

\textbf{Self-correction and verification.}
Prior work has explored iterative refinement as a way to improve an LLM's
initial response. Self-Refine uses model-generated feedback to revise an
output, Reflexion incorporates verbal feedback across attempts, CRITIC
grounds critiques through external tools, and Chain-of-Verification generates
and answers verification questions before revising a response
\cite{madaan2023selfrefine,shinn2023reflexion,gou2024critic,dhuliawala2024cov}.
Although these methods demonstrate the value of post-generation intervention,
self-correction can also damage initially correct answers. Tyen et al.\ found
that models were substantially better at correcting an error when given its
location than at locating the error themselves \cite{tyen2024errors}. This
distinction motivates StepGuard's separation of error detection, repair
generation, and regression-aware acceptance.

\textbf{Process supervision and error localization.}
Process supervision evaluates intermediate reasoning steps rather than only
the final answer. Process reward models have improved mathematical reasoning
by assigning step-level correctness signals \cite{lightman2023verify}, while
ProcessBench provides human-annotated traces identifying the earliest
erroneous reasoning step \cite{zheng2025processbench}. StepGuard does not train
a new process reward model. Instead, it combines inference-time verifier
signals and evaluates the resulting detector against ProcessBench annotations.
This permits direct measurement of error-detection precision, recall,
false-positive rate, and earliest-error localization under a frozen
development and held-out protocol.

\textbf{Localized reasoning repair.}
GLoRe combines global refinement with local refinement conditioned on the
location of the first reasoning error \cite{havrilla2024glore}. StepCo
similarly alternates process-level verification and revision, regenerating
reasoning from a detected low-confidence step \cite{wu2025stepco}. StepGuard
therefore does not claim that suffix-level regeneration is itself novel.
Its focus is the integration of externally evaluated error localization with
candidate-pool generation and an explicit acceptance stage designed to limit
correct-to-wrong regressions. We additionally compare localized repair with
complete trace regeneration and examine transfer across multiple model
providers. A controlled reproduction of StepCo remains an important direction
for future comparison.
```

### Proposed Framework overview — lines 203–426

Updated to define the input trace formally and separate detection, candidate
generation, and acceptance. It now calls the unmodified portion a “retained
prefix” rather than a “verified prefix,” because the absence of a detector flag
does not prove correctness.

The architecture figure was also updated to:

- remove the unevaluated evidence-alignment node;
- rename hallucination detection as process-level detection;
- show repair-candidate generation rather than suffix repair alone; and
- include suffix repair and complete regeneration as candidate modes.

Categories addressed: 2, 5, and 6.


**Exact revised LaTeX**

The framework prose is reproduced in full. For the architecture figure, unchanged TikZ positioning code is omitted and the exact revised labels and caption are shown.

```latex
\section{Proposed Framework}

StepGuard operates on a structured reasoning trace
\(S=(s_1,\ldots,s_n)\) and its parsed final answer. The framework separates
three decisions: whether and where the trace appears unreliable, how a repair
candidate is generated, and whether that candidate should replace the current
trace. This separation is important because detecting a suspicious step does
not establish that the trace is wrong, and reducing a detector-derived risk
score does not establish that a repaired answer is better.

The detector assigns a risk score to every reasoning step and identifies the
earliest step whose score exceeds an intervention threshold. By default,
StepGuard retains the preceding prefix and regenerates the suffix beginning at
the flagged step. We refer to this portion as the \emph{retained prefix}, not a
verified prefix, because the absence of a detector flag is not proof of
correctness. The implementation also supports complete trace regeneration,
which we use as a direct experimental baseline under the same rescoring and
acceptance pipeline.

Figure~\ref{fig:stepguard-framework} presents the overall architecture. Given
a question, StepGuard generates a structured trace, obtains step-level verifier
and contradiction scores, and computes an intervention point. A generator then
produces a repair candidate using either suffix repair or complete regeneration.
The candidate is rescored using the same detector and passed to a separately
configured acceptance policy. This modular design allows detection, candidate
generation, and acceptance behavior to be evaluated independently.

% Exact revised architecture-figure labels and caption:
\node[font=\small\bfseries] at (11.1,2.35)
{Process-Level Detection};

\node[box, fill=stageorange] (repair) at (11.8,-2.9)
{Repair Candidate\\Generation};

\node[box, fill=stageblue] (repaired) at (8.1,-2.9)
{Candidate\\Reasoning Trace};

\caption{Overview of the StepGuard framework. A structured reasoning
trace is evaluated using an LLM verifier and local contradiction model.
The resulting step-level scores determine whether and where intervention
is attempted. A candidate is generated through suffix repair or complete
regeneration, rescored, and evaluated using one of four acceptance policies.
The feedback path represents iterative candidate generation and rescoring.}
```

### Reasoning Generation — lines 427–447

Updated to specify:

- structured numbered steps and a separate parsed answer;
- GSM8K and StrategyQA task profiles;
- provider-independent generation, verification, repair, and judging
  interfaces; and
- OpenAI, Gemini, and Mistral-family support with local RoBERTa-NLI.

Categories addressed: 4 and 5.


**Exact revised LaTeX**

```latex
\subsection{Reasoning Generation}
\label{reasoning-generation}

Given an input question, StepGuard prompts a language model to generate a
structured reasoning trace followed by a separately parseable final answer.
The trace is represented as an ordered sequence
\(S=(s_1,\ldots,s_n)\), allowing each intermediate step to be scored while
retaining the final answer as a distinct evaluation target.

Task profiles define the generation prompt, trace parser, answer normalizer,
and correctness rule for each dataset. We evaluate mathematical reasoning with
GSM8K \cite{cobbe2021verifiers} and binary knowledge-intensive reasoning with
StrategyQA \cite{geva2021strategyqa}. The same detection, repair, candidate
rescoring, and acceptance interfaces are used for both profiles.

The provider interface supports OpenAI, Gemini, and Mistral-family models. In a
full-provider run, the selected hosted model performs reasoning generation,
step verification, repair generation, and acceptance judging, while
RoBERTa-NLI remains local. This design permits provider transfer without
changing the task profiles or acceptance-policy implementation.
```

### Process-Level Detection — lines 448–473

Replaces the older Hallucination Detection subsection. It now defines:

- the LLM verifier’s one-judgment-per-step output contract;
- strict rejection of malformed or misaligned responses;
- the local NLI contradiction signal; and
- the limitation that generic NLI is not a direct mathematical-correctness
  detector.

The unevaluated Evidence Alignment subsection was removed.

Categories addressed: 1, 5, and 6.


**Exact revised LaTeX**

```latex
\subsection{Process-Level Detection}
\label{hallucination-detection-module}

The evaluated implementation records two signals for every reasoning step:
an LLM-verifier score and a local contradiction score. These signals can be
used independently or combined through a configurable scoring rule.

\subsubsection{LLM Verifier}

Given the question and complete reasoning trace, the verifier returns one
judgment for each reasoning step together with an estimated probability
\(v_i\in[0,1]\) that step \(i\) is incorrect. Higher values therefore indicate
greater estimated error risk. Verifier responses are required to align
one-to-one with the parsed reasoning steps; malformed or misaligned responses
are rejected rather than silently truncated.

\subsubsection{Contradiction Signal}

For step \(s_i\), the contradiction detector uses up to two preceding reasoning
steps as the premise and \(s_i\) as the hypothesis. A local
RoBERTa-large-MNLI model \cite{liu2019roberta} produces a contradiction
probability \(c_i\in[0,1]\). This score is treated as an auxiliary consistency
signal rather than a direct mathematical-correctness judgment because generic
NLI models may respond unreliably to arithmetic expressions and valid
multi-step deductions.
```

### Risk Scoring and Error Localization — lines 474–526

Rewritten to define verifier-only, contradiction-only, weighted, and additive
risk formulas. It also defines:

- the earliest flagged step;
- aggregate mean trace risk;
- the weighted reference configuration;
- development-set operating-point selection; and
- the distinction between a discriminative score and a calibrated
  probability.

Categories addressed: 1 and 5.


**Exact revised LaTeX**

```latex
\subsection{Risk Scoring and Error Localization}
\label{hallucination-scoring}

StepGuard supports several prespecified scoring rules. Verifier-only and
contradiction-only scoring use

\[
r_i^{(V)}=v_i
\qquad\text{and}\qquad
r_i^{(C)}=c_i.
\]

The weighted rule is

\[
r_i^{(W)}=\min(1,w_vv_i+w_cc_i),
\]

where the evaluated weighted configuration uses \(w_v=0.75\) and
\(w_c=0.25\). We also retain an additive diagnostic rule,

\[
r_i^{(A)}=\min(1,v_i+c_i).
\]

These values define detector operating configurations; they should not be
interpreted as calibrated probabilities. When labeled development data are
available, the scoring rule and intervention threshold are selected on that
development partition and frozen before held-out evaluation. Experiments that
reuse historical candidate pools instead retain the scoring configuration
under which those candidates were generated and report it explicitly.

For a selected risk rule, a step is flagged when \(r_i>\tau\). The earliest
flagged step is

\[
i^{*}=\min\{\,i \mid r_i>\tau\,\},
\]

and becomes the intervention point for suffix repair. If no step exceeds
\(\tau\), the trace is not sent for repair. StepGuard also records aggregate
trace risk as

\[
R(S)=\frac{1}{n}\sum_{i=1}^{n}r_i,
\]

which is used to compare the current trace with a repair candidate. Error
localization and aggregate risk reduction are reported separately because a
lower value of \(R(S)\) does not necessarily imply a correct final answer.
```

### Targeted suffix-repair figure — around lines 527–698

The figure and caption now say “retained prefix,” not “verified prefix,” and
explicitly note that the detector has not proven the prefix correct.

Categories addressed: 5 and 6.


**Exact revised LaTeX**

Only the revised label and caption are shown; the surrounding TikZ positioning code is unchanged.

```latex
{Retained prefix}

\caption{Illustration of targeted suffix repair. The prefix preceding the
earliest flagged step is retained, while the flagged step and subsequent
reasoning are regenerated. The retained prefix has not been proven correct;
it is simply the portion not selected for intervention by the detector.}
```

### Candidate Generation and Frozen Candidate Pools — lines 699–728

Replaces the older Mitigation Module subsection. It adds:

- suffix and complete-regeneration candidate modes;
- frozen candidate-pool construction;
- stored parent traces, scores, answers, judge outputs, usage, and call
  metadata;
- offline acceptance-policy replay without new model calls; and
- the path-dependence limitation of a risk-only candidate trajectory.

Categories addressed: 2, 3, and 5.


**Exact revised LaTeX**

```latex
\subsection{Candidate Generation and Frozen Candidate Pools}
\label{mitigation-module}

When the detector identifies an intervention point \(i^{*}\), the default
suffix-repair mode retains \(s_1,\ldots,s_{i^{*}-1}\) and prompts the generator
to replace the remaining reasoning and final answer. Figure~
\ref{fig:targeted-suffix-repair} illustrates this operation. In the complete
regeneration condition, the original trace is discarded and the generator
instead produces a new solution from the question alone. Both candidate types
are parsed and rescored using the same task profile and detector.

For controlled acceptance-policy comparisons, StepGuard separates live
candidate construction from policy evaluation. Candidate construction follows
a risk-only trajectory and stores the original trace, every generated
candidate, its parent trace, parsed answer, detector scores, judge output, token
usage, and call metadata. The resulting candidate pool is then frozen.
Alternative acceptance policies can subsequently be replayed against the same
stored proposals without additional model calls or sampling variation.

Candidate generation is sequential and path-dependent. A later proposal is
valid only if its stored parent is the current trace under the replayed policy.
If a policy rejects an earlier proposal, replay stops rather than applying a
descendant generated from a trace that the policy never accepted. Consequently,
a frozen pool supports a controlled comparison over one shared candidate
trajectory; it is not an exhaustive search over every possible repair branch.
Iteration stops when no step exceeds the intervention threshold, a candidate
fails the applicable acceptance condition, risk improvement falls below a
configured continuation threshold, or the maximum number of iterations is
reached.
```

### Regression-Aware Repair Acceptance — lines 729–823

Substantially rewritten to match the implementation exactly. It defines:

- the non-increasing mean-risk gate;
- answer-support tolerance of 0.05;
- maximum predicted regression risk of 0.35;
- Strict Judge’s explicit-preference requirement;
- Updated Judge’s support and regression gates without strict preference; and
- Oracle Guard as gold-dependent diagnostic analysis rather than a universal
  upper bound.

Categories addressed: 3, 5, and 6.


**Exact revised LaTeX**

```latex
\subsection{Regression-Aware Repair Acceptance}
\label{regression-aware-repair-acceptance}

A lower detector-derived risk score does not guarantee a better answer.
StepGuard therefore treats candidate acceptance as a separate decision. Let
\(S\) be the current trace, \(C\) a candidate, and \(R(\cdot)\) the mean
step-level risk. Every policy first applies the risk gate

\[
g_R(S,C)=\mathbb{1}[R(C)\leq R(S)].
\]

For judge-aware policies, a separate model call returns four values:
the estimated support for the original answer \(p_o\), support for the
candidate answer \(p_c\), estimated regression probability \(p_{\mathrm{reg}}\),
and a binary preference \(b\) indicating whether the candidate is clearly
better. We define

\[
g_S=\mathbb{1}[p_c\geq p_o-\delta],
\qquad
g_Q=\mathbb{1}[p_{\mathrm{reg}}\leq\rho],
\]

where the evaluated configurations use support tolerance
\(\delta=0.05\) and maximum regression risk \(\rho=0.35\).

\begin{table}[t]
\centering
\caption{Acceptance policies applied to frozen repair candidates.}
\label{tab:acceptance_policies}
\renewcommand{\arraystretch}{1.15}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{p{2.2cm} c p{4.0cm} p{2.3cm}}
\toprule
\textbf{Policy} &
\textbf{Gold} &
\textbf{Acceptance condition} &
\textbf{Role} \\
\midrule
Risk-Only &
No &
\(g_R\) &
Permissive baseline \\

Strict Judge &
No &
\(g_R\land g_S\land g_Q\land b\) &
Conservative baseline \\

Updated Judge &
No &
\(g_R\land g_S\land g_Q\) &
Deployable guard \\

Oracle Guard &
Yes &
\(g_R\land\neg\text{gold-regression}\) &
Diagnostic only \\
\bottomrule
\end{tabular}
}
\end{table}

\textbf{Risk-Only.}
Risk-Only accepts any candidate whose mean measured risk does not increase.
It does not consider answer correctness and therefore isolates the behavior of
the detector-derived risk objective.

\textbf{Strict Judge Guard.}
Strict Judge requires non-increasing risk, acceptable candidate-answer support,
low estimated regression risk, and an explicit judge preference for the
candidate. This last requirement makes the policy conservative when the judge
considers the two traces similarly reliable.

\textbf{Updated Judge Guard.}
Updated Judge applies the same risk, support, and regression gates but does not
require the candidate to be judged strictly superior. It can therefore accept
an answer-preserving, risk-reducing candidate when the judge views the two
answers as comparably supported. It remains a model-based safeguard rather than
a guarantee against regression.

\textbf{Oracle Guard.}
Oracle Guard uses the gold answer to reject any candidate that changes a
currently correct answer into an incorrect one. It is used only for diagnostic
analysis and is not deployable. Because proposal generation is path-dependent,
it should not be interpreted as a universal upper bound on achievable
accuracy.

These policies allow detection, candidate quality, and acceptance behavior to
be analyzed separately. None of them establishes that lower measured risk is
equivalent to a corrected reasoning process; final-answer transitions and
process-level localization metrics must be reported independently.
```

### Experimental Setup — lines 824–1013

Completely rewritten. The opening study-design table separates five studies:

1. ProcessBench detector validation;
2. acceptance-policy replay;
3. suffix versus complete regeneration;
4. cross-verifier ProcessBench comparison; and
5. full-provider transfer.


**Exact revised LaTeX**

```latex
\section{Experimental Setup}
\label{experimental-setup}

We organize the evaluation into five studies, summarized in
Table~\ref{tab:study-design}. Separating these studies prevents detector
calibration, repair generation, acceptance policy, and provider choice from
being conflated in a single end-to-end accuracy result.

\begin{table*}[t]
\centering
\caption{Evaluation studies and their roles. Record counts are reported per
dataset and, for provider comparisons, per provider.}
\label{tab:study-design}
\renewcommand{\arraystretch}{1.12}
\small
\begin{tabular}{p{3.0cm} p{3.2cm} p{2.2cm} p{7.0cm}}
\toprule
\textbf{Study} & \textbf{Data} & \textbf{Records} & \textbf{Primary question} \\
\midrule
Detector validation &
ProcessBench GSM8K &
100 development + 300 held-out &
Can the detector identify erroneous traces and localize the first erroneous
step against human annotations? \\

Acceptance-policy replay &
StrategyQA + GSM8K &
200 + 100 &
How do four acceptance policies trade correction opportunities, regressions,
and measured risk on identical frozen candidates? \\

Repair-scope comparison &
StrategyQA + GSM8K &
200 + 100 &
How does targeted suffix repair compare with complete trace regeneration under
identical intervention triggers and one-shot generation? \\

Cross-verifier comparison &
ProcessBench GSM8K development &
100 per verifier &
How do OpenAI, Gemini, and Ministral verifiers differ under a shared prompt and
verifier-only detector? \\

Full-provider transfer &
StrategyQA + GSM8K &
20 + 20 per provider &
Does the complete generation--verification--repair--judge pipeline operate
across OpenAI, Mistral, and Gemini, and how does provider choice change its
behavior? \\
\bottomrule
\end{tabular}
\end{table*}
```

#### Datasets and Partitions — lines 877–902

Adds exact dataset sources, split selection, ProcessBench development/held-out
counts, blinded gold handling, and fixed transfer-subset selection.


**Exact revised LaTeX**

```latex
\subsection{Datasets and Partitions}
\label{datasets}

GSM8K contains grade-school mathematical word problems with numerical reference
answers \cite{cobbe2021verifiers}. The downstream GSM8K studies use the first
100 examples from the public test split. StrategyQA contains binary questions
requiring implicit factual and commonsense reasoning
\cite{geva2021strategyqa}. Its downstream study combines two disjoint
100-example subsets of the public training split, producing 200 traces. The
StrategyQA setting is closed-book and does not use retrieved evidence.

For external detector validation, we use the 400-trace GSM8K partition of
ProcessBench \cite{zheng2025processbench}. Each trace is labeled with either the
zero-based index of its first erroneous step or \(-1\) when every step is
correct. Using a fixed seed, we partition these traces into 100 labeled
development examples and 300 held-out examples. The development split contains
52 erroneous and 48 fully correct traces; the held-out split contains 155
erroneous and 145 fully correct traces. Gold fields were removed from the
held-out scoring inputs and stored separately until predictions and detector
configurations were frozen.

The full-provider transfer study uses fixed 20-example subsets drawn with seed
2603 from the prepared StrategyQA and GSM8K pools after excluding earlier smoke
examples. These samples are exploratory rather than estimates of general
provider quality.
```

#### Models and Prompt Contracts — lines 903–934

Adds exact model identifiers and roles, including the distinction between the
dated OpenAI snapshot and preserved older `gpt-5.4-mini` artifacts. It also
describes the generation, verification, repair, and judge response contracts.


**Exact revised LaTeX**

```latex
\subsection{Models and Prompt Contracts}
\label{models}

The primary ProcessBench detector study uses the dated OpenAI model
\texttt{gpt-5.4-mini-2026-03-17} as the step verifier at temperature zero.
RoBERTa-large-MNLI \cite{liu2019roberta} supplies the local contradiction
scores. The larger downstream acceptance and repair-scope candidate pools were
generated earlier using the OpenAI service identifier
\texttt{gpt-5.4-mini} at temperature 0.2; these artifacts are preserved rather
than regenerated.

The exploratory cross-verifier study compares
\texttt{gpt-5.4-mini-2026-03-17},
\texttt{gemini-3.5-flash-lite}, and
\texttt{ministral-14b-2512}. The end-to-end full-provider study instead uses
\texttt{gpt-5.4-mini-2026-03-17},
\texttt{gemini-3.5-flash-lite}, and
\texttt{mistral-small-2603}. Within each end-to-end condition, the same hosted
provider performs initial generation, step verification, repair generation,
and acceptance judging; RoBERTa-NLI remains local.

Generation prompts require numbered reasoning steps and a separately parseable
final answer. The ProcessBench verifier prompt requests exactly one indexed
judgment per supplied step, including an estimated probability of error.
Repair prompts contain the question, current trace, intervention point, and,
for suffix repair, the retained prefix. Judge prompts compare the current and
candidate traces and return candidate preference, original-answer support,
candidate-answer support, and estimated regression risk in a structured
response. Step-count mismatches or malformed structured responses are treated
as provider failures and retried under the recorded retry policy rather than
silently repaired or truncated.
```

#### Detector Selection Protocol — lines 935–953

Adds the prespecified weight and threshold search, selection tie-breakers, and
the rule that configurations were frozen before held-out labels were joined.


**Exact revised LaTeX**

```latex
\subsection{Detector Selection Protocol}

On the 100 labeled ProcessBench development traces, we compare verifier-only,
contradiction-only, additive, and weighted detectors over a prespecified
threshold grid from 0.05 to 0.95. The weighted search considers verifier weights
from 0 to 1 in increments of 0.05, with the contradiction weight set to the
complement. Selection first maximizes official ProcessBench F1, followed by
exact-label accuracy, evaluable-step F1, lower evaluable-step false-positive
rate, and proximity to the reference configuration.

Before held-out labels are joined, we freeze two detector configurations:
the reference weighted detector
\((w_v=0.75,w_c=0.25,\tau=0.20)\) and the development-selected verifier-only
detector \((\tau=0.05)\). Both are evaluated from the same frozen verifier and
NLI outputs on the 300 held-out traces, avoiding a second model sample.
Post-error steps are excluded from per-step classification metrics because
ProcessBench labels only the first error and does not independently establish
the correctness of later steps.
```

#### Frozen Downstream Comparisons — lines 954–979

Adds the controlled policy replay and repair-scope protocols, preserves the
historical weighted detector for those pools, and explains why provider latency
is descriptive rather than a direct speed ranking.


**Exact revised LaTeX**

```latex
\subsection{Frozen Downstream Comparisons}

The acceptance-policy study replays Risk-Only, Strict Judge, Updated Judge, and
Oracle Guard over the same one-shot suffix-repair candidate pools. All four
policies therefore receive identical original traces, proposals, detector
scores, answers, and stored judge outputs. The oracle uses reference answers
only to diagnose avoidable correct-to-wrong transitions.

The repair-scope study compares one suffix-repair candidate with one completely
regenerated trace for each triggered record. Both conditions use the same
original traces, detector scores, intervention decisions, model settings,
rescoring pipeline, and Updated Judge acceptance policy. The preserved
downstream pools use the weighted detector
\((w_v=0.75,w_c=0.25,\tau=0.20)\), an improvement continuation threshold of
0.02, and at most one candidate per record. These settings remain fixed because
the purpose is a paired comparison of already generated candidates, not a
retrospective application of the ProcessBench-selected detector.

For the full-provider transfer study, all providers use the same prepared
records, task profiles, weighted risk formula, threshold 0.20, at most two
repair iterations, and concurrency one. Provider-specific rate limiters,
retries, and checkpointing are recorded as execution conditions. Because free
and account-specific limits differ, wall-clock runtime is reported
descriptively and is not treated as an intrinsic model-speed ranking.
```

#### Metrics and Statistical Analysis — lines 980–1013

Replaces proxy precision/recall with true ProcessBench metrics. Adds:

- official ProcessBench F1 and exact localization;
- conventional trace and evaluable-step classification metrics;
- final-answer transitions;
- token, latency, retry, HTTP 429, and failure measurements;
- 10,000-sample paired bootstrap intervals; and
- exact paired McNemar tests.

Categories addressed: 1–5.


**Exact revised LaTeX**

```latex
\subsection{Metrics and Statistical Analysis}
\label{evaluation-metrics}

For ProcessBench, the primary metric is the official benchmark F1: the harmonic
mean of exact first-error localization accuracy on erroneous traces and
correct-trace accuracy on fully correct traces. This quantity is distinct from
conventional classification F1. We additionally report overall exact-label
accuracy, trace-level error-detection precision, recall, F1, false-positive
rate, raw confusion counts, and precision, recall, and F1 over evaluable steps.

For downstream repair experiments, we report original and final accuracy,
wrong-to-correct corrections, correct-to-wrong regressions, attempted and
accepted repairs, and mean measured risk reduction. Efficiency and reliability
metrics include generation and total pipeline tokens, provider calls, latency,
rate-limit waiting, retries, HTTP 429 responses, and unrecovered failures.
These are direct measurements; the earlier proxy precision and recall based on
repair activity are not used as detector-validity metrics.

ProcessBench point estimates and paired detector differences use 95\% stratified
nonparametric percentile-bootstrap intervals with 10,000 fixed-seed resamples.
The acceptance-policy analysis likewise uses 10,000 paired, stratified
bootstrap resamples over the frozen records. Exact paired McNemar tests are
reported for observed final-answer differences in the repair-scope and
cross-provider comparisons. Given the small number of answer transitions,
downstream accuracy comparisons are interpreted descriptively rather than as
evidence of broad superiority.

All prepared subsets, configurations, prediction files, candidate pools,
per-record outcomes, execution metrics, and analysis reports are stored as
versioned JSON or JSONL artifacts. Dataset manifests and frozen ProcessBench
plans record source revisions, selection seeds, and SHA-256 hashes; resumable
checkpoints preserve completed work without overwriting earlier experiment
directories.
```

### Ground-Truth Detector Validation — lines 1022–1102 (new results)

Adds the central 300-trace held-out ProcessBench table. Main result:

- official F1: 0.620 to 0.673;
- exact-label accuracy: 66.7% to 73.3%;
- trace precision: 84.5% to 95.6%;
- trace recall: 70.3% to 69.7%;
- trace false-positive rate: 13.8% to 3.4%; and
- evaluable-step F1: 0.606 to 0.683.

The interpretation is deliberately narrow: the verifier contains useful
mathematical process-error signal, while the evaluated NLI weighting mainly
adds false positives.

Category addressed: 1.


**Exact revised LaTeX**

```latex
\subsection{Ground-Truth Detector Validation}

Table~\ref{tab:processbench-heldout} reports the frozen comparison on 300
held-out ProcessBench GSM8K traces. The development-selected verifier-only
detector improves official ProcessBench F1 from 0.620 to 0.673 and exact
trace-label accuracy from 66.7\% to 73.3\%. The paired improvements are 0.0528
(95\% CI [0.0161, 0.0907]) and 6.7 percentage points
([3.3, 10.0]), respectively.

\begin{table*}[t]
\centering
\caption{Held-out ProcessBench GSM8K detector results. Intervals are 95\%
stratified bootstrap intervals from 10,000 paired resamples.}
\label{tab:processbench-heldout}
\renewcommand{\arraystretch}{1.12}
\small
\begin{tabular}{lccc}
\toprule
\textbf{Metric} &
\textbf{Weighted reference} &
\textbf{Verifier-only selected} &
\textbf{Paired change} \\
\midrule
Official ProcessBench F1 &
0.620 [0.549, 0.682] &
\textbf{0.673 [0.603, 0.735]} &
\textbf{+0.0528 [0.0161, 0.0907]} \\

Exact trace-label accuracy &
66.7\% [61.7, 71.3] &
\textbf{73.3\% [69.0, 77.7]} &
\textbf{+6.7 pp [3.3, 10.0]} \\

First-error localization &
48.4\% [40.6, 56.1] &
51.6\% [43.9, 59.4] &
+3.2 pp [-0.6, 7.7] \\

Correct-trace accuracy &
86.2\% [80.7, 91.7] &
\textbf{96.6\% [93.1, 99.3]} &
\textbf{+10.3 pp [5.5, 15.9]} \\

Trace precision &
84.5\% [79.2, 90.0] &
\textbf{95.6\% [91.8, 99.1]} &
\textbf{+11.1 pp [5.7, 16.3]} \\

Trace recall &
70.3\% [63.2, 77.4] &
69.7\% [62.6, 76.8] &
-0.6 pp [-4.5, 3.2] \\

Trace false-positive rate &
13.8\% [8.3, 19.3] &
\textbf{3.4\% [0.7, 6.9]} &
\textbf{-10.3 pp [-15.9, -5.5]} \\

Evaluable-step F1 &
0.606 [0.543, 0.669] &
\textbf{0.683 [0.623, 0.742]} &
\textbf{+0.0772 [0.0411, 0.1146]} \\
\bottomrule
\end{tabular}
\end{table*}

In raw counts, the selected detector reduces false alarms on the 145 correct
traces from 20 to 5 while detecting 108 of 155 erroneous traces, compared with
109 for the weighted reference. Exact first-error localizations increase from
75 to 80, and exact predictions over all traces increase from 200 to 220. Thus,
the improvement primarily reflects higher precision and correct-trace
preservation rather than higher error-trace recall.

The useful detector signal in this setting comes predominantly from the LLM
verifier. Adding the RoBERTa-NLI contradiction score at weight 0.25 increases
false positives without improving recall. This does not show that NLI is
universally unhelpful; it shows that generic NLI contradiction scores are not
reliable mathematical-error evidence at the evaluated operating point.
Moreover, the selected scores are discriminative operating values, not
well-calibrated probabilities.
```

### Acceptance-Policy Tradeoffs — lines 1103–1158 (new results)

Adds the frozen replay table for StrategyQA 200 and GSM8K 100:

- Risk-Only: one correction and four regressions in total;
- Strict Judge: no accepted repairs or answer transitions;
- Updated Judge: 29 accepted repairs and no answer transitions; and
- Oracle: diagnostic only, one correction and no regressions.

The text reports the paired confidence intervals and frames Updated Judge as a
safer observed operating point that also blocks the only correction.

Category addressed: 3.


**Exact revised LaTeX**

```latex
\subsection{Acceptance-Policy Tradeoffs}

Table~\ref{tab:acceptance-results} reports offline policy replay over identical
frozen suffix-repair candidates. Risk-Only accepts the greatest number of
candidates but produces one correction and four regressions across the combined
300 traces. Updated Judge accepts 29 of 60 attempted repairs without producing
either a correction or a regression.

\begin{table*}[t]
\centering
\caption{Acceptance-policy replay on frozen one-shot candidates. Oracle results
use gold answers and are diagnostic only.}
\label{tab:acceptance-results}
\renewcommand{\arraystretch}{1.10}
\scriptsize
\begin{tabular}{llcccccc}
\toprule
\textbf{Dataset} & \textbf{Policy} &
\textbf{Original acc.} & \textbf{Final acc.} &
\textbf{W$\rightarrow$C} & \textbf{C$\rightarrow$W} &
\textbf{Accepted/attempted} & \textbf{Mean risk reduction} \\
\midrule
StrategyQA &
Risk-Only & 79.0\% & 78.0\% & 1 & 3 & 26/44 & 0.0082 \\
&
Strict Judge & 79.0\% & 79.0\% & 0 & 0 & 0/44 & 0.0000 \\
&
Updated Judge & 79.0\% & 79.0\% & 0 & 0 & 21/44 & 0.0075 \\
&
Oracle & 79.0\% & 79.5\% & 1 & 0 & 23/44 & 0.0076 \\
\midrule
GSM8K &
Risk-Only & 99.0\% & 98.0\% & 0 & 1 & 9/16 & 0.0018 \\
&
Strict Judge & 99.0\% & 99.0\% & 0 & 0 & 0/16 & 0.0000 \\
&
Updated Judge & 99.0\% & 99.0\% & 0 & 0 & 8/16 & 0.0009 \\
&
Oracle & 99.0\% & 99.0\% & 0 & 0 & 8/16 & 0.0009 \\
\bottomrule
\end{tabular}
\end{table*}

Relative to Updated Judge, Risk-Only final accuracy is one percentage point
lower on each dataset. The paired 95\% intervals are [-3.0, +1.0] points on
StrategyQA and [-3.0, 0.0] on GSM8K. These intervals and the small transition
counts do not support a general claim that one deployable policy is superior.

Instead, the policies expose a safety--utility tradeoff. Strict Judge avoids
regressions by rejecting every candidate, but consequently achieves no measured
risk reduction. Updated Judge occupies a less conservative operating point,
accepting risk-reducing candidates while preserving final correctness in these
pools. However, it also rejects the only available final correction. Its result
is therefore evidence of the best observed safety profile in this sample, not
evidence that its judge is universally accurate or optimally calibrated.
```

### Suffix Repair versus Complete Regeneration — lines 1159–1210 (new results)

Adds the missing full-regeneration baseline on StrategyQA 200 and GSM8K 100.
It reports accuracy, transitions, accepted candidates, generation tokens,
pipeline tokens, and descriptive wall time.

Main conclusion: complete regeneration uses fewer generation tokens on both
datasets. End-to-end token cost is lower on StrategyQA but slightly higher on
GSM8K because more candidates reach the judge. The paper therefore removes the
claim that suffix repair is inherently more efficient.

Category addressed: 2.


**Exact revised LaTeX**

```latex
\subsection{Suffix Repair versus Complete Regeneration}

Table~\ref{tab:repair-scope} compares repair scope under identical original
traces and intervention triggers. On StrategyQA, suffix repair preserves 79.0\%
accuracy, whereas full regeneration introduces one regression and finishes at
78.5\%. With only one discordant record, the two-sided exact McNemar
\(p\)-value is 1.0. Both methods preserve 99.0\% accuracy on GSM8K, and neither
method corrects an originally wrong answer on either dataset.

\begin{table*}[t]
\centering
\caption{One-shot suffix repair and complete regeneration. Tokens include
provider-reported usage; pipeline totals also include verification and judging.}
\label{tab:repair-scope}
\renewcommand{\arraystretch}{1.10}
\scriptsize
\begin{tabular}{llccccccc}
\toprule
\textbf{Dataset} & \textbf{Candidate mode} &
\textbf{Original} & \textbf{Final} &
\textbf{W$\rightarrow$C} & \textbf{C$\rightarrow$W} &
\textbf{Accepted/attempted} &
\textbf{Generation tokens} & \textbf{Pipeline tokens} \\
\midrule
StrategyQA &
Suffix & 79.0\% & 79.0\% & 0 & 0 & 21/44 & 12,674 & 45,130 \\
&
Full & 79.0\% & 78.5\% & 0 & 1 & 25/44 & 9,309 & 41,608 \\
\midrule
GSM8K &
Suffix & 99.0\% & 99.0\% & 0 & 0 & 8/16 & 5,325 & 17,924 \\
&
Full & 99.0\% & 99.0\% & 0 & 0 & 12/16 & 4,115 & 18,291 \\
\bottomrule
\end{tabular}
\end{table*}

Contrary to a simple efficiency argument for localized repair, complete
regeneration uses 26.6\% fewer generation tokens on StrategyQA and 22.7\% fewer
on GSM8K. The retained prefix and more detailed repair instructions increase
suffix-repair input length enough to outweigh its smaller generated suffix.
End-to-end behavior is task-dependent: full regeneration uses 7.8\% fewer
measured pipeline tokens on StrategyQA but 2.0\% more on GSM8K because more
candidates proceed to acceptance judging.

Observed wall times are also descriptive. On StrategyQA, suffix and full
regeneration take 109.36 and 81.89 seconds; on GSM8K they take 37.78 and
43.47 seconds. The conditions were not counterbalanced and local initialization
differed, so these values do not establish a causal latency advantage. The
evidence supports suffix repair as a localized intervention mechanism, not as
an inherently cheaper alternative to complete regeneration.
```

### Cross-Verifier ProcessBench Study — lines 1211–1254 (new results)

Adds the shared 100-trace development comparison:

- OpenAI has the strongest overall ProcessBench and step F1 balance;
- Gemini has the highest precision and lowest false-positive rate; and
- Ministral has the highest recall but the largest false-positive rate.

The section states that this is development-set behavior, not a held-out model
ranking.

Category addressed: 4.


**Exact revised LaTeX**

```latex
\subsection{Cross-Verifier ProcessBench Study}

Table~\ref{tab:cross-verifier} compares three verifier models on the same 100
labeled ProcessBench development traces. Each verifier uses its
development-selected threshold under the verifier-only risk rule.

\begin{table}[t]
\centering
\caption{Exploratory verifier comparison on the shared 100-trace ProcessBench
development set. Threshold selection and measurement use the same data.}
\label{tab:cross-verifier}
\renewcommand{\arraystretch}{1.08}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lccc}
\toprule
\textbf{Metric} & \textbf{OpenAI} & \textbf{Gemini} & \textbf{Ministral} \\
\midrule
Selected \(\tau\) & 0.05 & 0.20 & 0.20 \\
Official PB F1 & \textbf{0.699} & 0.679 & 0.613 \\
Exact error localization & \textbf{55.8\%} & 51.9\% & 50.0\% \\
Correct-trace accuracy & 93.8\% & \textbf{97.9\%} & 79.2\% \\
Exact-label accuracy & \textbf{74.0\%} & \textbf{74.0\%} & 64.0\% \\
Trace precision & 92.7\% & \textbf{97.1\%} & 81.1\% \\
Trace recall & 73.1\% & 65.4\% & \textbf{82.7\%} \\
Trace false-positive rate & 6.3\% & \textbf{2.1\%} & 20.8\% \\
Evaluable-step F1 & \textbf{0.680} & 0.659 & 0.593 \\
\bottomrule
\end{tabular}
}
\end{table}

OpenAI provides the strongest balance in this sample, Gemini behaves most
conservatively, and Ministral behaves most aggressively. Gemini attains the
highest precision and lowest false-positive rate but misses more error traces;
Ministral attains the highest recall but produces substantially more false
alarms. Strict schema validation requires 21 corrective calls for Gemini and 29
for Ministral, compared with none for OpenAI.

Because threshold selection and reporting use the same 100 development traces,
these values characterize operating behavior rather than held-out provider
rankings. They nevertheless show that verifier choice changes the
precision--recall and localization properties of an otherwise unchanged
detector architecture.
```

### Full-Provider Transfer — lines 1255–1322 (new results)

Adds the end-to-end OpenAI, Mistral, and Gemini comparison over the same 20
StrategyQA and 20 GSM8K examples. It reports:

- original and policy-specific final accuracy;
- correction/regression behavior;
- attempted and accepted repair iterations;
- judge preference behavior;
- calls, tokens, retries, HTTP 429 responses, other failed attempts;
- wall time; and
- configured rate-limit waiting.

The section demonstrates operational transfer while explicitly declining to
rank provider quality from the small sample.

Category addressed: 4.


**Exact revised LaTeX**

```latex
\subsection{Full-Provider Transfer}

Table~\ref{tab:provider-transfer} summarizes the exploratory end-to-end
40-record comparison. All providers begin at or above 34/40 correct, and all
three are 20/20 on the GSM8K subset before intervention. Consequently, nearly
all answer-transition evidence comes from the 20 StrategyQA examples.

\begin{table}[t]
\centering
\caption{Combined final accuracy over 20 StrategyQA and 20 GSM8K examples per
provider. Oracle is diagnostic.}
\label{tab:provider-transfer}
\renewcommand{\arraystretch}{1.08}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lccccc}
\toprule
\textbf{Provider} & \textbf{Original} & \textbf{Risk} &
\textbf{Strict} & \textbf{Updated} & \textbf{Oracle} \\
\midrule
OpenAI & 34/40 & \textbf{35/40} & 34/40 & 34/40 & \textbf{35/40} \\
Mistral & 35/40 & 35/40 & 35/40 & 35/40 & \textbf{36/40} \\
Gemini & 34/40 & 34/40 & 34/40 & 34/40 & 34/40 \\
\bottomrule
\end{tabular}
}
\end{table}

Under Risk-Only, OpenAI produces one correction and no regression; Mistral
produces one correction and one regression; Gemini produces neither. Updated
Judge produces no answer transition for any provider. Pairwise exact McNemar
tests on StrategyQA all yield \(p=1.0\), so the one-record differences do not
support model-quality conclusions.

The providers nevertheless exhibit different intervention dynamics. Under
Risk-Only, OpenAI accepts 11 of 14 attempted repair iterations, Mistral accepts
19 of 47, and Gemini accepts 20 of 36. Gemini is also the only provider whose
judge regularly prefers repaired traces, preferring 11 of 20 judged proposals;
the OpenAI and Mistral judges prefer none. Acceptance therefore depends on the
provider-specific verifier and judge behavior, not only on the shared framework.

\begin{table*}[t]
\centering
\caption{Provider usage and reliability over both 20-record transfer subsets.
Gemini's three failed attempts were HTTP 503 responses recovered by retries.}
\label{tab:provider-operations}
\renewcommand{\arraystretch}{1.08}
\small
\begin{tabular}{lrrrrrrr}
\toprule
\textbf{Provider} & \textbf{Logical calls} & \textbf{Tokens} &
\textbf{Retries} & \textbf{HTTP 429} & \textbf{Other failed attempts} &
\textbf{Wall time (s)} & \textbf{Rate-limit wait (s)} \\
\midrule
OpenAI & 119 & 39,920 & 0 & 0 & 0 & 187.1 & 0.0 \\
Mistral & 193 & 70,207 & 0 & 0 & 0 & 1,175.0 & 909.9 \\
Gemini & 172 & 69,436 & 3 & 0 & 3 & 3,527.7 & 2,960.8 \\
\bottomrule
\end{tabular}
\end{table*}

The wall-time values are dominated by configured rate limiting: approximately
84\% of Gemini's runtime and 77\% of Mistral's runtime consist of deliberate
waiting. They therefore should not be read as intrinsic provider speed.
All three providers complete generation, verification, repair, judging,
checkpointing, and policy replay, demonstrating operational transfer while
also showing that proposal volume, error-detection behavior, and judge
preference are model-dependent.
```

### Overall Interpretation — lines 1323–1340 (new subsection)

Synthesizes the bounded conclusions and states the unresolved evidence gaps:
native/StrategyQA process validation, sparse transitions, GSM8K saturation,
small provider subsets, and no controlled StepCo reproduction.

Categories addressed: 1–6.


**Exact revised LaTeX**

```latex
\subsection{Overall Interpretation}

The studies support three bounded conclusions. First, StepGuard's LLM verifier
provides measurable process-error signal on held-out, labeled GSM8K-style
traces, while the evaluated NLI weighting increases false positives. Second,
regression-aware acceptance can prevent observed harmful answer changes, but
the same conservatism can block genuine corrections. Third, localized suffix
repair and provider transfer are operational mechanisms rather than guarantees
of accuracy or efficiency.

The remaining evidence gaps are consequential. Process-level validity has not
yet been established for native StepGuard or StrategyQA traces; the downstream
candidate pools contain very few answer transitions; GSM8K is nearly saturated;
and the provider-transfer subsets are exploratory. A direct controlled
comparison with StepCo is also not included. These limitations constrain the
paper's claims to detector validity in the evaluated mathematical setting and
descriptive downstream safety and transfer behavior.
```

### Limitations and Scope — lines 1341–1380 (new section)

Adds explicit limitations covering:

- external mathematical traces rather than native StepGuard traces;
- no StrategyQA process labels;
- ProcessBench’s first-error-only annotation contract;
- non-probabilistic risk scores;
- sparse downstream transitions and one candidate sample per trigger;
- the separation between the new detector study and historical downstream
  pools;
- exploratory cross-provider samples;
- the unpinned identifier in preserved OpenAI artifacts;
- no complete StepCo/GLoRe reproduction; and
- imperfect judge calibration.

Category addressed: 6 and all remaining claim boundaries.


**Exact revised LaTeX**

```latex
\section{Limitations and Scope}

The strongest ground-truth result is limited to externally generated
ProcessBench GSM8K traces. Native StepGuard generation and repair traces have
not been manually annotated, and StrategyQA lacks equivalent process-level
labels. ProcessBench identifies only the first erroneous step, so later steps
in an erroneous trace cannot be treated as independently labeled examples.
The selected verifier score is also an operating signal rather than a
calibrated probability.

The downstream studies contain few final-answer transitions. The GSM8K sample
begins at 99\% accuracy in the larger frozen comparison and at 100\% in the
20-example provider subsets, leaving little opportunity to measure correction
ability. StrategyQA provides more errors but remains limited to 200 preserved
traces for the acceptance and repair-scope studies. Each repair condition uses
one frozen sample per trigger, so the results do not capture generation
variance across repeated candidates or decoding seeds.

The development-selected ProcessBench detector was not applied retrospectively
to the previously generated downstream candidate pools. Those pools retain
their original weighted detector so that historical candidates and paired
comparisons remain unchanged. Consequently, the detector-validation and
downstream-repair results establish different components of the framework but
do not constitute one newly calibrated end-to-end experiment.

The cross-verifier thresholds are selected and measured on the same 100-trace
development set, and the full-provider study uses only 40 records per provider.
These experiments demonstrate operational transfer and reveal behavioral
differences, but they do not rank provider quality or isolate model capability
from prompt sensitivity. Some preserved downstream pools also use the
unpinned service name \texttt{gpt-5.4-mini}, which weakens exact long-term
reproducibility.

Finally, StepCo and GLoRe are close conceptual comparisons, but this study does
not reproduce their complete training and verification pipelines. The current
full-regeneration baseline addresses repair scope but is not a substitute for a
controlled StepCo comparison. Judge-based acceptance also remains imperfect:
the evaluated guard blocks observed regressions but also blocks the only
available final correction.
```

### Conclusion — lines 1381–1419

Completely rewritten. The conclusion now summarizes the ProcessBench evidence,
the safety/correction tradeoff, the negative suffix-efficiency result, and
cross-provider behavior without claiming universal accuracy improvement.

It prioritizes four next steps:

1. annotate native and StrategyQA traces;
2. reproduce StepCo under controlled conditions;
3. evaluate harder/larger samples with repeated seeds; and
4. improve acceptance-judge calibration.


**Exact revised LaTeX**

```latex
\section{Conclusion}

StepGuard treats process-level intervention as three separate problems:
detecting and localizing a suspected error, generating a candidate repair, and
deciding whether that candidate should replace the current trace. This
decomposition permits each component to be evaluated without assuming that a
lower internal risk score implies a better answer.

On 300 held-out ProcessBench GSM8K traces, the development-selected
verifier-only detector achieves an official ProcessBench F1 of 0.673,
95.6\% trace precision, and a 3.4\% false-positive rate. Relative to the
weighted verifier--NLI reference, it improves exact trace-label accuracy from
66.7\% to 73.3\% while maintaining comparable recall. The result provides
direct evidence that the LLM verifier can identify process errors in the
evaluated mathematical setting and shows that the RoBERTa-NLI contribution
primarily increases false positives at the tested weight.

Frozen downstream comparisons expose the remaining difficulty. Risk-Only
acceptance produces one correction but four regressions across 300 traces,
whereas Updated Judge accepts 29 risk-reducing repairs with no final-answer
transition. This is a safer observed operating point, but not a correction
gain. Complete regeneration also uses fewer generation tokens than suffix
repair on both datasets, demonstrating that localized repair should not be
claimed as inherently more efficient.

Exploratory OpenAI, Gemini, and Mistral-family experiments show that the same
architecture can operate across providers, while verifier precision, recall,
proposal volume, and judge preference remain model-dependent. The central
result is therefore not that StepGuard universally improves answer accuracy,
but that process-level detection, repair generation, and regression control
must be measured separately.

The highest-priority extensions are process annotation of native and
StrategyQA traces, a controlled StepCo reproduction, evaluation on harder and
larger samples with repeated generation seeds, and improved calibration of
acceptance judgments. Extending the frozen ProcessBench protocol to its MATH,
OlympiadBench, and OmniMath partitions would further test whether the selected
detector transfers beyond GSM8K-style reasoning.
```

### Bibliography — lines 1438–1456

Added three references required by the new positioning:

- Tyen et al., “LLMs Cannot Find Reasoning Errors, but Can Correct Them Given
  the Error Location”;
- Havrilla et al., GLoRe; and
- Wu et al., StepCo.


**Exact revised LaTeX**

```latex
\bibitem{tyen2024errors}
G. Tyen, H. Mansoor, V. Carbune, P. Chen, and T. Mak,
``LLMs Cannot Find Reasoning Errors, but Can Correct Them Given the Error Location,''
in \emph{Findings of the Association for Computational Linguistics: ACL 2024},
pp. 13894--13908, 2024.

\bibitem{havrilla2024glore}
A. Havrilla, S. C. Raparthy, C. Nalmpantis, J. Dwivedi-Yu,
M. Zhuravinskyi, E. Hambro, and R. Raileanu,
``GLoRe: When, Where, and How to Improve LLM Reasoning via Global and Local Refinements,''
in \emph{Proceedings of the 41st International Conference on Machine Learning},
vol. 235, pp. 17719--17733, 2024.

\bibitem{wu2025stepco}
Z. Wu, Q. Zeng, Z. Zhang, Z. Tan, C. Shen, and M. Jiang,
``Enhancing Mathematical Reasoning in LLMs by Stepwise Correction,''
in \emph{Proceedings of the 63rd Annual Meeting of the Association for
Computational Linguistics}, pp. 21602--21623, 2025.
```

## Material deliberately removed or replaced

- The old proxy precision/recall/F1 interpretation.
- The claim that weighted verifier plus NLI is better than either signal.
- The claim that suffix repair is inherently computationally cheaper.
- The claim that Oracle Guard is a universal upper bound.
- The claim that Updated Judge is universally the best deployable policy.
- The unevaluated Evidence Alignment method subsection.
- The old “Aggressive” and “Calibrated” downstream tables that conflated
  detector triggering with acceptance policy.
- A case study whose candidate traces were not shared across policies and
  therefore did not support the intended controlled comparison.
- Broad statements that StepGuard has already generalized process-level
  validity to StrategyQA.

## Work explicitly deferred rather than claimed as completed

- Controlled StepCo reproduction.
- Manual process annotation of native StepGuard and StrategyQA traces.
- Larger and harder downstream samples with repeated generation seeds.
- Held-out cross-verifier comparison for Gemini and Ministral.
- ProcessBench transfer to MATH, OlympiadBench, and OmniMath.
- Final archival code/data release information.
