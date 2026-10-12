# StepGuard

StepGuard is a research framework for detecting risky steps in multi-step LLM reasoning, regenerating a candidate continuation, and deciding whether that intervention should be accepted without causing a correct-to-wrong answer regression.

The project studies a distinction that final-answer accuracy alone misses: a repair can lower an internally measured reasoning-risk score while making the final answer worse. StepGuard therefore separates process-level detection, candidate generation, candidate rescoring, and regression-aware acceptance.

> **Research status:** This repository contains an active experimental implementation. Results should be interpreted as evidence about the evaluated datasets, models, prompts, and frozen candidate pools—not as a claim that one detector or acceptance policy is universally best.

## How StepGuard works

```text
Question
  -> generate structured reasoning trace
  -> score each reasoning step
       - LLM verifier probability of error
       - local RoBERTa-MNLI contradiction score
  -> locate the earliest step above the risk threshold
  -> generate a candidate intervention
       - targeted suffix repair, or
       - full-trace regeneration baseline
  -> rescore the candidate
  -> apply an acceptance policy
  -> report final accuracy, regressions, corrections, risk, usage, and latency
```

For the weighted detector, step risk is

```text
risk_i = verifier_weight * p_wrong_i
       + contradiction_weight * p_contradiction_i
```

The implementation also supports verifier-only, contradiction-only, and additive scoring. Prompt construction and task-specific answer normalization are centralized in [`src/task_profiles.py`](src/task_profiles.py).

## Supported tasks and providers

| Component | Current support |
|---|---|
| Tasks | GSM8K-style numerical reasoning (`math`) and StrategyQA yes/no reasoning (`strategyqa`) |
| Hosted providers | OpenAI, Mistral, and Gemini |
| Local scorer | `FacebookAI/roberta-large-mnli` |
| Candidate generation | Targeted suffix repair and full regeneration |
| Acceptance policies | Risk-only, strict judge guard, updated judge guard, and diagnostic oracle guard |
| Evaluation | Original/final accuracy, W→C corrections, C→W regressions, repair activity, measured risk reduction, token usage, latency, retries, and provider errors |

In the exploratory provider-transfer study, the selected provider performed generation, verification, repair, and acceptance judging; RoBERTa NLI remained local.

| Provider | Evaluated identifier | Reproducibility note |
|---|---|---|
| OpenAI | `gpt-5.4-mini-2026-03-17` | Dated snapshot used in the paired provider study and ProcessBench evaluation |
| Mistral | `mistral-small-2603` | Pinned model identifier |
| Gemini | `gemini-3.5-flash-lite` | Stable non-`latest` name, but not a dated immutable snapshot |

## Repository layout

```text
configs/    Experiment configurations and frozen settings
data/       Small prepared inputs and manifests; generated runs are ignored
scripts/    Dataset freezing, ProcessBench, reporting, and offline analyses
src/        StepGuard implementation
tests/      Mocked and offline regression tests
```

Generated experiment directories under `data/runs/`, downloaded ProcessBench data, local papers, and private planning documents are intentionally excluded from Git.

## Environment

The experiments were developed with Python 3.12. A pinned dependency manifest is deferred until the remaining experiments are finalized. For the current code, the principal packages are:

```powershell
py -m pip install typer PyYAML openai mistralai google-genai httpx torch transformers datasets
```

The first NLI-backed run downloads `FacebookAI/roberta-large-mnli` through Hugging Face. Offline unit tests mock model and provider behavior and do not require API calls.

### API credentials

Credentials are read only from process environment variables and should never be committed:

```powershell
$env:OPENAI_API_KEY="<your key>"
$env:MISTRAL_API_KEY="<your key>"
$env:GEMINI_API_KEY="<your key>"
```

Only set the variable required by the selected provider. Provider rate limits are account-specific; verify current limits in the relevant provider console before running a configuration. Mistral and Gemini configurations record the limits used for the completed experiments.

## Offline validation

Run the full mocked/offline test suite from the repository root:

```powershell
py -m unittest discover -s tests
```

The current suite covers provider response parsing and retries, rate limiting, checkpoint/resume behavior, candidate-pool construction, task profiles, NLI batching, generation modes, ProcessBench evaluation, acceptance-policy replay, and metrics accounting.

No API key is required for the test suite.

## Recommended experiment workflow

The frozen candidate-pool workflow is the recommended interface. It lets multiple acceptance policies reuse identical generated candidates without making additional provider or NLI calls.

### 1. Generate original traces

```powershell
py -m src.cli generate-traces `
  --config configs/strategyqa_openai_100_suffix_repair_one_shot.yaml
```

Use `--resume` to continue from a compatible generation checkpoint.

### 2. Build and freeze the candidate pool

```powershell
py -m src.cli build-candidate-pool `
  --config configs/strategyqa_openai_100_suffix_repair_one_shot.yaml
```

Candidate pools contain frozen original scores, candidate traces, candidate scores, stored judge outputs, generation errors, and parent-child relationships. Use `--resume` after an interrupted compatible run.

### 3. Apply an acceptance policy offline

```powershell
py -m src.cli apply-candidate-policy `
  --config configs/strategyqa_openai_100_suffix_repair_one_shot.yaml
```

`apply-candidate-policy` does not call a hosted model or the NLI scorer. To compare another policy against the same candidates, use a configuration with the desired `repair_acceptance.mode` and pass the frozen pool explicitly with `--input`.

### 4. Evaluate outcomes

```powershell
py -m src.cli evaluate `
  --config configs/strategyqa_openai_100_suffix_repair_one_shot.yaml
```

Evaluation writes aggregate metrics and per-record outcomes, including original/final correctness, wrong-to-correct corrections, correct-to-wrong regressions, repair activity, and measured risk changes.

### Offline acceptance-policy sensitivity analysis

When the referenced frozen pools are available locally:

```powershell
py scripts/analyze_acceptance_policies.py `
  --config configs/acceptance_policy_analysis.yaml
```

This replays four policies on identical one-shot candidates and calculates paired, stratified bootstrap intervals. It makes no provider or NLI calls.

## Important configuration fields

| YAML section | Field | Meaning |
|---|---|---|
| `model` | `provider` | `openai`, `mistral`, or `gemini` |
| `model` | `name` | Exact hosted model identifier |
| `model` | `temperature` | Sampling temperature |
| `model` | `max_output_tokens` | Per-call output cap |
| `candidate_generation` | `mode` | `suffix_repair` or `full_regeneration` |
| `scoring` | `risk_formula` | `weighted`, `verifier_only`, `contradiction_only`, or `additive` |
| `scoring` | `risk_threshold` | Step-level intervention threshold, τ |
| `scoring` | `improvement_threshold` | Minimum improvement used to continue iterative repair |
| `scoring` | `max_iters` | Maximum generated repair candidates per record |
| `repair_acceptance` | `mode` | Acceptance policy |
| `repair_acceptance` | `support_tolerance` | Allowed decrease in judged answer support |
| `repair_acceptance` | `max_regression_risk` | Maximum judge-estimated regression risk |
| `execution` | `max_concurrency` | Maximum concurrent hosted requests |
| `execution` | provider limit fields | Account-specific request/token limits used by the rate limiter |

The submitted detector used a weighted score with verifier weight `0.75`, contradiction weight `0.25`, and threshold `0.20`. A later ProcessBench development/held-out study selected verifier-only scoring with threshold `0.05` for mathematical reasoning. These are reported as separate detector operating points rather than silently replacing the submitted configuration.

## Acceptance policies

- **Risk-only (`risk_only`)** accepts a candidate when mean measured risk does not increase.
- **Strict judge guard (`strict_judge_guard`)** additionally requires the judge to explicitly prefer the repaired solution.
- **Updated judge guard (`judge_guard`)** requires non-worsening measured risk, adequate repaired-answer support, and judge-estimated regression risk below the configured ceiling; explicit preference is not required.
- **Oracle guard (`oracle_guard`)** uses the gold answer to block correct-to-wrong transitions. It is diagnostic only and cannot be deployed.

The updated judge guard should be understood as a safety-oriented operating point, not a universally optimal policy.

## Current evidence

### ProcessBench detector validation

Detector settings were selected on 100 labeled ProcessBench GSM8K development traces, frozen, and then evaluated once on 300 held-out traces.

| Held-out metric | Submitted weighted detector | Development-selected verifier-only detector |
|---|---:|---:|
| ProcessBench F1 | 0.620 | **0.673** |
| Exact trace-label accuracy | 66.7% | **73.3%** |
| Error-detection precision | 84.5% | **95.6%** |
| Error-detection recall | 70.3% | 69.7% |
| False-positive rate | 13.8% | **3.4%** |
| Step-level F1 | 0.606 | **0.683** |

This result validates the detector against externally labeled mathematical reasoning traces and shows that RoBERTa-NLI added false positives in this setting. It does not establish equivalent calibration for StrategyQA.

### Suffix repair versus full regeneration

A paired one-shot comparison used identical intervention triggers and acceptance logic.

| Dataset | Suffix final accuracy | Full-regeneration final accuracy | Generation tokens: suffix / full | Complete pipeline tokens: suffix / full |
|---|---:|---:|---:|---:|
| StrategyQA, n=200 | 79.0% | 78.5% | 12,674 / 9,309 | 45,130 / 41,608 |
| GSM8K, n=100 | 99.0% | 99.0% | 5,325 / 4,115 | 17,924 / 18,291 |

Full regeneration used fewer generation tokens on both datasets. End-to-end savings did not transfer consistently because more full-regeneration candidates sometimes reached acceptance judging. StepGuard therefore does not claim that suffix repair is inherently more token-efficient.

### Acceptance-policy sensitivity

On the same frozen one-shot suffix candidates:

| Dataset | Policy | Final accuracy | W→C | C→W | Accepted / attempted |
|---|---|---:|---:|---:|---:|
| StrategyQA, n=200 | Risk-only | 78.0% | 1 | 3 | 26 / 44 |
| StrategyQA, n=200 | Updated judge | 79.0% | 0 | 0 | 21 / 44 |
| GSM8K, n=100 | Risk-only | 98.0% | 0 | 1 | 9 / 16 |
| GSM8K, n=100 | Updated judge | 99.0% | 0 | 0 | 8 / 16 |

The updated judge prevented the four regressions observed under risk-only, but it also blocked the only risk-improving correction. Exact event counts remain primary because transition events were sparse.

### Exploratory three-provider transfer

OpenAI, Mistral, and Gemini completed the full provider-specific pipeline on the same 20 StrategyQA and 20 GSM8K records.

| Provider | Original combined accuracy | Logical calls | Total tokens | Retries |
|---|---:|---:|---:|---:|
| OpenAI | 34/40 | 119 | 39,920 | 0 |
| Mistral | 35/40 | 193 | 70,207 | 0 |
| Gemini | 34/40 | 172 | 69,436 | 3 |

The sample is exploratory and too small for provider-quality claims. Its main value is showing that the architecture transfers operationally and that proposal rates and judge behavior differ materially across providers.

Detailed provider reports are available in:

- [`mistral_cross_model_transfer_report.md`](mistral_cross_model_transfer_report.md)
- [`openai_vs_mistral_paired_comparison_report.md`](openai_vs_mistral_paired_comparison_report.md)
- [`openai_vs_mistral_vs_gemini_paired_comparison_report.md`](openai_vs_mistral_vs_gemini_paired_comparison_report.md)

## Reproducibility conventions

- Configurations record model identifiers, task profiles, sampling parameters, thresholds, acceptance settings, concurrency, retries, and rate-limit assumptions.
- Generation and candidate-pool commands support atomic checkpoints and compatible resume.
- Execution metrics record logical calls, attempts, token usage, elapsed time, retries, failures, and configured rate-limit waiting.
- Candidate pools decouple costly generation from offline policy comparison.
- Dataset preparation records stable IDs and provenance manifests where available.
- ProcessBench development and held-out partitions are separated; held-out labels were not exposed to detector selection.
- API keys are never stored in configurations or output manifests.

## Known limitations and deferred work

- Process-level ground-truth validation currently covers ProcessBench mathematical reasoning, not native StrategyQA traces.
- The three-provider experiment uses only 20 records per dataset and one seed.
- Each provider verified its own generations; cross-provider generator/verifier combinations remain to be tested.
- GSM8K is nearly saturated for the strongest evaluated generators and offers little correction headroom.
- A direct StepCo reproduction and comparisons with additional process-reward or self-correction baselines are deferred.
- Dependency pinning and compact public result packaging will be finalized after the remaining experiments.
- The oracle policy requires gold answers and is never a deployable condition.

## Citation and release status

StepGuard is research in progress following reviewer feedback on an earlier submission. Citation metadata and a formal software release will be added with the next paper version. The main contribution is framed around process-level detection, frozen candidate evaluation, and regression-aware acceptance—not around claiming that suffix regeneration itself is novel.
