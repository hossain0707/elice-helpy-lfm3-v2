# Data attribution and redistribution scope

No raw training dataset is redistributed. Acquire the pinned non-test sources through the recorded configuration and code. License labels are source-card evidence, not a universal guarantee about every underlying problem's provenance. Small source-derived validation references retain the attribution below.

| Source | Pinned revision | Card license | Use |
|---|---|---|---|
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | `740312add88f781978c0658806c59bc2815b9866` | MIT | Mathematics |
| [OpenMathInstruct-2](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2) | `469216e3f46f4dacf476b382e192485ea51a143e` | CC BY 4.0 | Reviewed strata; augmented_math excluded |
| [NuminaMath-1.5](https://huggingface.co/datasets/AI-MO/NuminaMath-1.5) | `1b05109f9e5c1ad06c0663519502416c30b300f8` | Apache 2.0 card; mixed underlying provenance | Reviewed strata; olympiads excluded |
| [AI2 ARC](https://huggingface.co/datasets/allenai/ai2_arc) | `210d026faf9955653af8916fad021475a3f00453` | CC BY-SA 4.0 | Science replay |
| [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) | `4bb6404fdc6cacfda99d4ac4205087b89d32030c` | CC BY 4.0 | Programming replay |
| [MathQA](https://huggingface.co/datasets/allenai/math_qa) | `c4f1cc784c04c4957b50c97858f23893b633eea6` | Apache 2.0 card; AQuA-RAT provenance caveats | Compared; excluded from training |

`configs/source_approvals.json` records exact card URLs and scope caveats. MathQA's upstream ZIP URL is mutable even though its loader/card revision is pinned; acquired byte/record hashes are the integrity authority. Audits are bounded, not universal correctness certification. Attribution/share-alike terms remain attached to source material; the project's MIT code license does not relicense datasets.

Base model, native tokenizer and template: Liquid AI, [LFM3-1.7B at the recorded revision](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/f382538cba9c99c6706a608e91c567c7b530b751), under the included LFM Open License v1.0. Its commercial-use limitation remains applicable. The modified derivative is explicitly named Helpy LFM3 V2. Adapter configuration changes only private cache-path/revision metadata; weights/tokenizer/template remain unchanged.

The issued Elice assessment is not included publicly. Elice and Liquid AI names identify context/origin, without endorsement or transfer of third-party rights.
