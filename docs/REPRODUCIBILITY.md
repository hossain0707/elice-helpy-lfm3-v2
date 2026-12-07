# Reproducibility

## Evidence review

The public companion notebook displays all recorded results and charts without execution. Issued assessment prompts and candidate contact fields remain private. Displays are labeled recorded—not fresh model inference. Install the pinned Python 3.12 requirements as in README. `configs/requirements.complete.lock` records the observed 114-package Linux environment.

## Selected adapter and actual inference

The release configuration pins the base revision and immutable Hugging Face artifact revision. `python -m src.release.infer --query "Explain grams and kilograms"` verifies all published file hashes before loading. `HELPY_ADAPTER_PATH` can specify a local folder with matching artifacts. The CLI `--device` selects auto/cuda/cpu; availability and memory are checked. Missing/corrupt artifacts fail, never retrain or substitute the base model.

Only public base ID/revision metadata replaces the private cache path in the published adapter configuration. Original and portable configuration hashes are disclosed. Weights, tokenizer and chat template remain byte-identical. Optimizer/recovery payloads stay in the verified private backup.

## Intentional fresh reconstruction

Original acquisition, QA, formatting, tokenization, objective, recovery and evaluation code is retained. The following are executable stages, not publication-time experiments. Use a new Linux Python 3.12 GPU workspace with the measured dependencies and sufficient storage:

```bash
python -m src.release.reproduce --stage initialize --workspace ./reproduction
cd reproduction
python -m src.release.reproduce --stage environment
python -m src.release.reproduce --stage acquire
python -m src.release.reproduce --stage clean
python -m src.release.reproduce --stage compose
python -m src.release.reproduce --stage preprocess
python -m src.release.reproduce --stage baseline
# Read NEW baseline outputs and complete their exact-hash *.reviews.json packets.
python -m src.release.reproduce --stage review-baseline
python -m src.release.reproduce --stage smoke --authorize-training
python -m src.release.reproduce --stage pilot-replay --authorize-training
# Review new pilot outputs; rerun the same stage to resume.
python -m src.release.reproduce --stage pilot-kl --authorize-training
# Only if deliberately accepting the recorded failed-pilot policy:
python -m src.release.reproduce --stage train --authorize-training --accept-failed-pilot --reviewer "your name"
```

Datasets/model revisions and the WASI archive are pinned. Source-quality decisions are reusable only when exact source-record hashes match. Drift requires investigation, not silent substitution. MBPP code is tested only inside the checksum-verified capability-limited WASI runtime, never unrestricted host Python. No raw datasets are hosted here.

The pipeline deliberately pauses at epoch semantic-review boundaries. New answers require new judgments. To reproduce the recorded owner-authorized deferral until the configured second epoch, after epoch 1 is completely checkpointed at its review boundary:

```bash
python -m src.release.reproduce --stage continue-epoch2 --authorize-training --accept-failed-pilot --reviewer "your name"
python -m src.release.reproduce --stage train --authorize-training --accept-failed-pilot --reviewer "your name"
```

This creates a separate recovery checkpoint advancing completed-epoch bookkeeping while preserving optimizer, scheduler, RNG and adapter tensors. It does not relabel reviews as passed. Complete the new native/Helpy review packets and resume as directed. The immutable epoch-boundary checkpoints remain available. `--stage select` applies minimum validation loss after complete epochs are actually recorded; retention acceptance remains separate.

This staged reconstruction has not been rerun for publication. Different hardware/library kernels need not produce bit-identical new weights. The published adapter is the historical artifact for reproducing recorded model behavior; retraining is a separate experiment. CUDA/BF16 was measured; CPU/FP16 forward compatibility is an unverified candidate.

## Review and reporting

New model outputs cannot inherit published scores. The scorer requires full coverage and exact protocol, record, answer and raw-generation hashes; it rejects invalid ranges and stale judgments. Disclose AI assistance. Preserve operational failures and report workflows separately from final-answer correctness. Numerical figures have editable SVG files and corresponding source data; no chart is the sole evidence.
