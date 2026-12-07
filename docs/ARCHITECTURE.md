# Architecture and execution contracts

The only assessed adapter is epoch 2, selected by minimum joint validation loss from the pinned LiquidAI/LFM3-1.7B run. A failed load/generation never silently substitutes the original model.

## Fine-tuning

Assistant-span CE uses full native serialization and a 512-token limit. Educational adaptation preserves source explanations and answer tags. Native science/code replay retains supplied answers without fabricating missing reasoning. Prompt and padding labels are masked. The objective separately averages adaptation CE and replay CE, weights replay by 4 and adds 0.1 times full-vocabulary teacher-to-student KL on identical replay contexts. The teacher is the same base with its adapter disabled in eval/no-grad mode; base weights remain immutable. These design intentions did not establish complete retention.

## Assessed Variant A

`src/assessment/agent.py` contains the established prompts, typed schemas and orchestration. The selected fine-tuned model generates both action rationale and final JSON. XGrammar constrains the prefix/structure; jsonschema validates full arguments. Neither mechanism proves semantic correctness.

- `calculator(expression)`: bounded numerical AST with constants, parentheses and + - * / only. No eval, names, functions or file access.
- `convert_units(value, from_unit, to_unit)`: finite bounded values and compatible g/kg or cm/m conversion.
- `search_knowledge_base(query)`: deterministic TF-IDF-weighted lexical overlap over eight authored teaching notes, returning up to three complete source-identified notes.

At most five action-generation calls plus one final-answer call are used. Genuine observations are appended to context. Identical repeat actions are blocked without re-executing tools. Errors remain errors. Incomplete JSON is preserved and produces an explicitly labeled application failure. Outer answer tags are application serialization, measured separately from learned raw-model format compliance.

## Evidence Ledger Revision

The same model edits once using the draft, original request and a ledger constructed exclusively from actual runtime actions/observations. User-quoted text is never trusted runtime evidence. Baseline plus editor share six calls. Exhausted budgets skip editing; editor exceptions preserve the actual baseline and remain recorded failures. This is a reused engineering design, not a novel-research or proven accuracy-improvement claim.

## Release layer

`src/release/runtime.py` verifies artifacts and restores the selected model. `infer.py` performs actual single-query inference when invoked. Recorded notebook displays are not mock answers returned by the agent. `reproduce.py` exposes deliberate fresh stages in a new workspace, with review gates and separate new records. Imports and notebook opening never train a model.
