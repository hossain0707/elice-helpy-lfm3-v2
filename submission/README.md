# LFM3 V2 — public submission companion

**[Open the notebook](Elice_Helpy_LFM3_V2_MD_NAJMUL_HOSSAIN.ipynb)** · [Download the notebook](https://raw.githubusercontent.com/hossain0707/elice-helpy-lfm3-v2/main/submission/Elice_Helpy_LFM3_V2_MD_NAJMUL_HOSSAIN.ipynb) · [Model adapter](https://huggingface.co/hossain0909/Elice-Helpy-LFM3-1.7B-LoRA-V2)

This is the public companion for the retention experiment: mixed educational data, capability replay, frozen-base KL regularization, bounded tools and evidence-led revision. It includes all five engineering reflections and actual outcomes. Issued assessment wording and private contact fields are excluded.

## Read first

All recorded results and charts are visible without execution. Validation likelihood improved, but the additional retention criteria failed. The editor did not improve accuracy on its three-case test. These negative results are retained rather than presented as a universally better model.

## Run CPU-only reporting

Prepare the pinned Python 3.12 reporting dependencies in `requirements-report.txt`. After restarting the kernel, run this temporary cell before the notebook setup:

```python
import os
os.environ["HELPY_CPU_REPORT_ONLY"] = "1"
```

Continue through the cells in order. A complete checkout reuses its hash-verified source/evidence runtime; a standalone notebook downloads the small immutable runtime bundle if needed. No model weights are loaded and no training starts. The setup now discovers a valid checkout from either the repository root or `submission/`.

## Selected-model execution

Default mode restores the pinned base plus the exact selected adapter and initializes the agent. It does not retrain. Optional fresh demonstrations require `HELPY_RUN_LIVE=1` before setup, the full model dependencies and suitable hardware. Fresh answers need fresh semantic review. [Hardware, setup and staged reproduction](../docs/REPRODUCIBILITY.md).

## Release boundaries

The move and reader-guide changes preserve every saved output, execution count and notebook provenance field. Core training, agent and scoring modules are unchanged. Prior CUDA/BF16 loading evidence is separate from new forward/generation verification; CPU/FP16 forward compatibility remains unverified. The custom LFM model-license assessment eligibility is unresolved.

[Repository overview](../README.md) · [Companion-file verification](../docs/PUBLIC_SUBMISSION_UPDATE_20261208.md)
