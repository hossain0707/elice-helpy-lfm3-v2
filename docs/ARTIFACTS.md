# Artifact inventory

| Location | Purpose |
|---|---|
| Public notebook | Author-created implementation/results; no issued wording or email |
| src/training, src/data, src/evaluation | Established fine-tuning/preparation/review code, copied unchanged |
| src/assessment | Assessed Variant A, tools, frozen cases, editor and rubric scorer |
| src/release | Verified portable restoration, reporting and explicit reproduction |
| configs/training.json | Exact assessed training configuration |
| evidence/dataset_manifest.json, token_lengths.json | Frozen split/fingerprints and measured lengths |
| evidence/epoch_*, baseline/ | Complete comparable authored development outputs and reviews |
| evaluation/part2, part3, part4* | Every actual trace/reference/review/scored record |
| evaluation/part1_validation | Three actual validation generations and explanation review |
| evidence/training_log.jsonl | Actual numeric events; public copy omits GPU UUID only |
| evidence/publication_transformations.json | Original/exported hashes for explicit metadata redactions and projections |
| docs/figures/ | Editable SVG, PNG previews and numerical evidence sources |
| licenses/ | Model license and dataset attribution |

Not published: issued template, private worksheet/contact fields, credentials, tunnel/connection metadata, virtual environments, caches, base weights, raw datasets, optimizer/recovery payloads or rejected checkpoint payloads. Original working artifacts remain intact. Baseline exports contain all forty authored development questions per condition; forty source-derived validation examples outside that comparison are omitted with explicit disclosure, not cherry-picked from development results.
