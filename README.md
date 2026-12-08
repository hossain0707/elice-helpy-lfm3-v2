# Helpy LFM3 V2

[![CPU verification](https://github.com/hossain0707/elice-helpy-lfm3-v2/actions/workflows/verify.yml/badge.svg)](https://github.com/hossain0707/elice-helpy-lfm3-v2/actions/workflows/verify.yml)
Retention-aware language-model adaptation, bounded ReAct tool use and reproducible educational evaluation—with explicit measurement of regressions and unsuccessful experiments.

**[Open the public submission notebook](submission/Elice_Helpy_LFM3_V2_MD_NAJMUL_HOSSAIN.ipynb)** · [Reader guide](submission/README.md) · [Model adapter](https://huggingface.co/hossain0909/Elice-Helpy-LFM3-1.7B-LoRA-V2) · [Research findings](research/FINDINGS.md) · [Reproduction](docs/REPRODUCIBILITY.md) · [Evidence inventory](docs/ARTIFACTS.md)

Developed by **MD NAJMUL HOSSAIN** for the Elice AI Engineer (AX AI) assessment. This public repository contains the author's implementation and results. Issued assessment wording and candidate contact fields remain in the separate private submission worksheet. This is not an official Elice or Liquid AI product.

## Engineering contributions

This is a follow-up to the [first LFM3 experiment](https://github.com/hossain0707/elice-helpy-learning-assistant-mini-project). It tests a different data mixture and retention objective; results across the two projects are not a controlled leaderboard comparison. The [8 December organization review](docs/PUBLIC_SUBMISSION_UPDATE_20261208.md) documents the public notebook move and preservation checks.

- Pinned-source acquisition and conservative QA across six dataset candidates, with five sources retained for training.
- Rank-4 LoRA with native capability replay, assistant-span supervision and frozen-base KL regularization.
- Two complete epochs, 1,386 optimizer updates, atomic recovery and minimum-validation-loss selection.
- Model-driven ReAct with restricted arithmetic, dimensional conversion and source-identified knowledge search, bounded by **six total model calls** per query.
- Exact-hash semantic review separating correct answers, explanations, workflow execution, structural formatting and operational failures.
- A bounded evidence-ledger editor with an honest negative result: no answer-accuracy improvement on the three recorded cases.

## Architecture

```mermaid
flowchart LR
    Q[Educational question] --> M[Selected LFM3 + LoRA]
    M --> A[Typed JSON action]
    A --> C[Restricted calculator]
    A --> U[Unit conversion]
    A --> K[Teaching-note search]
    C --> O[Actual observation]
    U --> O
    K --> O
    O --> M
    M --> F[Helpy answer + complete trace]
    F --> E[Optional evidence-ledger revision]
    O --> E
    E --> R[Revised answer or retained baseline]
```

The selected model chooses the action, arguments and final answer. Tools execute real functions. Schema constraints enforce structure, not semantic correctness. Baseline and optional revision share the six-call budget. [Architecture and tool contracts](docs/ARCHITECTURE.md).

## Dataset preparation

**53,712 acquired records → 22,509 quality-filtered records → 13,847 complete sequences of at most 512 tokens.** The seeded, group-aware split contains **11,077 training / 2,770 validation** examples (80/20 with integer rounding; seed 42). Another 8,662 examples exceeded the limit and were excluded without truncating mathematical content.

| Source | Training | Validation | Role |
|---|---:|---:|---|
| GSM8K | 5,842 | 1,479 | Mathematical adaptation |
| OpenMathInstruct-2 | 2,026 | 526 | Reviewed mathematical adaptation |
| NuminaMath-1.5 | 2,239 | 500 | Reviewed mathematical adaptation |
| AI2 ARC | 884 | 233 | Native science replay |
| MBPP | 86 | 32 | Native programming replay |

MathQA was compared but excluded after reviewed intermediate-calculation/units issues. OpenMath `augmented_math` and Numina `olympiads` strata were excluded under the recorded policy. Arithmetic annotations, exact/number-masked overlap, explanations, ambiguity and published code tests were checked proportionately. These checks do not certify an error-free corpus or exhaustive semantic separation. [Sources, revisions, licenses and decisions](licenses/DATA_SOURCES.md).

Raw datasets and base-model weights are **not redistributed here**. Source manifests, quality decisions and executable acquisition/preprocessing code are included.

![Actual retained lengths and training composition](docs/figures/dataset.png)

## Training

| Setting | Recorded configuration |
|---|---|
| Base | `LiquidAI/LFM3-1.7B` |
| Base revision | `f382538cba9c99c6706a608e91c567c7b530b751` |
| Adapter | LoRA rank 4, alpha 8, dropout 0.05; `q_proj`, `v_proj` |
| Trainable parameters | 292,864 |
| Learning rate | 0.000003 |
| Microbatch / accumulation | 1 / 16 |
| Sequence length / epochs | 512 / 2 |
| Replay / KL weights | 4.0 / 0.1; temperature 1 |
| Optimizer updates / example presentations | 1,386 / 22,154 |
| Selected model | Epoch 2; minimum joint validation loss |

The teacher is the same frozen base with the adapter disabled, evaluated on identical replay contexts. CE supervises assistant spans only. Replay contains **970 unique training examples**; weighting does not create additional data. [Exact configuration](configs/training.json) · [Objective implementation](src/training/objective.py).

![Recorded training and validation curves](docs/figures/training.png)

| Validation metric | Original model | Epoch 1 | Selected epoch 2 |
|---|---:|---:|---:|
| Assistant-token NLL | 1.188172 | 0.998799 | 0.919680 |
| Perplexity | 3.281079 | 2.715018 | 2.508488 |

The same mixed validation split contains 2,770 examples / 530,287 supervised tokens. Training-objective and validation-loss scales differ. The required three-example generation sample achieved ROUGE-L **0.474150 ± 0.153581** (sample SD), with three structurally formatted outputs; its small size does not establish general mathematical performance.

## Original versus adapted model

Forty authored development questions per prompting condition, with identical conditions within each comparison. These are diagnostic results, not a public leaderboard or independent human certification.

| Condition | Original | Epoch 1 | Selected epoch 2 |
|---|---:|---:|---:|
| Native final answers correct | 34/40 | 36/40 | 35/40 |
| Native explanations correct | 30/40 | 29/40 | 30/40 |
| Helpy final answers correct | 37/40 | 38/40 | 37/40 |
| Helpy explanations correct | 35/40 | 33/40 | 32/40 |
| Raw Helpy format | 38/40 | 33/40 | 35/40 |

![Separate answer, explanation and raw-format measurements](docs/figures/model_comparison.png)

Lower perplexity did **not** establish complete capability preservation. Both epochs failed the frozen additional retention criteria. Epoch 2 is retained under the original minimum-validation-loss rule, with that conflict disclosed. No further training was performed to improve presentation.

## Agent and innovation results

| Recorded suite | Answer accuracy | Workflow success | Operational failures | Mean / P95 latency |
|---|---:|---:|---:|---:|
| Six demonstrations | 6/6 | 4/6 | 0/6 | 11.888 / 16.716 s |
| Frozen 15-question evaluation | 10/15 | 9/15 | 4/15 | 13.784 / 30.908 s |
| Three innovation baselines | 2/3 | 2/3 | 0/3 | 17.385 / 21.063 s |
| Three ledger revisions | 2/3 | 2/3 | 1/3 editor failures | 29.658 / 36.132 s |

The 15 questions cover mathematics, probability, statistics, STEM, programming and data science: five easy, five hard and five adversarial. Accuracy: **100% easy, 40% hard, 60% adversarial**. Composite **0.757333**; mean faithfulness **3.600/5**, clarity **3.667/5**. False abstention is 0/13 answerable cases under the frozen policy; four operational failures are reported separately. [Questions, references, judgments and complete traces](evaluation/part3/).

![Reviewed accuracy and actual latency](docs/figures/agent_evaluation.png)

Composite: `0.4*correct + 0.2*format_ok + 0.2*faithfulness/5 + 0.2*clarity/5`. Its format term also credits valid application error wrappers; it is not learned raw-model compliance or a semantic reliability guarantee.

The editor preserved a wrong gross-plus-packaging calculation in Y01, failed on incomplete JSON in Y02 (retaining the correct baseline), and added a supported citation without changing correctness in Y03. Composite decreased **0.800000 → 0.773333**; mean latency increased **17.385 → 29.658 s**. No semantic improvement is claimed.

## Installation and actual inference

Measured runtime: Linux, Python 3.12.16, PyTorch 2.8.0+cu128, CUDA 12.8, A100 **MIG 3g.40gb (39.5 GiB visible)**, eight accessible CPUs and 96 GiB RAM. Full physical GPU/host capacity was not assumed. Peak recorded training allocation: **4,129,221,632 bytes**; reserved memory: **5,658,116,096 bytes**. These measurements do not establish minimum requirements for every workload.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
python -m src.release.infer --device auto --query "Explain grams and kilograms."
```

The loader verifies all adapter/tokenizer hashes and restores the pinned base plus exact selected weights. Compatible CUDA is preferred: BF16 when supported, otherwise FP16 as a candidate. CPU/FP32 is a RAM-checked fallback candidate. **New release-path CPU/FP16 forward compatibility has not been verified.** Missing/corrupt artifacts fail; no automatic training or base-only substitution occurs.

## Reproducibility and evidence

Recorded notebook results are visible immediately and labeled separately from fresh execution. Default execution restores the selected checkpoint without retraining. Optional live demonstrations and staged fresh training require explicit action. New outputs require new semantic judgments. [Instructions and limitations](docs/REPRODUCIBILITY.md).

- [Final measured summaries](evaluation/final_results.json)
- [Integrity manifest](evidence/model_integrity_manifest.json)
- [Observed dependency lock](configs/requirements.complete.lock)
- [Failure analysis](research/FINDINGS.md)
- [Verification scope](docs/VERIFICATION.md)

No extra training, new generations or architecture experiments were conducted during finalization. CPU reports and software tests are distinct from model evaluation. Original research artifacts and earlier projects remain unchanged.

## Licensing and attribution

Author-created code: [MIT](LICENSE). The adapter and native tokenizer/template are subject to the [LFM Open License v1.0](licenses/LFM-Open-License-v1.0.txt), including its commercial-use limitation. This is **not represented as an OSI-approved model license**; Elice eligibility under its open-source-model requirement remains unresolved. [Dataset attribution](licenses/DATA_SOURCES.md). No institutional endorsement or rights ownership over third-party materials is implied.

[Author: MD NAJMUL HOSSAIN](https://github.com/hossain0707)
