# LFM3 V2 engineering findings

## Scope

Only actual V2 runs are evidence here. Previous Qwen/LFM3 V1, Grounded ReAct and expanded RAG results are not imported. Semantic judgments are AI-assisted and bound to protocol, whole-record, answer and raw-generation hashes. No independent human certification or population-generalization claim is made.

## Dataset and retention strategy

Six candidates yielded 53,712 acquired records. Five contributed to training; MathQA did not. QA retained 22,509 before length filtering: 33 reviewed exclusions, 15,000 source-policy exclusions, 14,473 stratum exclusions, 1,271 duplicates and 426 invalid records account for the difference. The 298 lexical links use number-masked four-gram Jaccard with rare-gram candidates (threshold 0.82), not exhaustive semantic deduplication.

Full serialization excluded 8,662 overlength records. Seed-42 group-aware splitting produced 11,077 training / 2,770 validation sequences, with no shared template groups. The unique training count is below the initial 20k–30k target; the deviation is disclosed. Two epochs' 22,154 presentations are not additional unique examples. Shorter retained mathematics may introduce length/difficulty selection bias.

Rank-4 q/v LoRA has 292,864 trainable parameters, replay weight 4 and KL weight 0.1. The corrected pilot study addressed replay oversampling. Pilot failures remained recorded; the owner explicitly accepted proceeding. Two complete epochs / 1,386 optimizer updates finished. There are 1,385 measured optimizer log rows: the missing row is not interpolated. Checkpoint state independently verifies update/sample counts.

On the same 2,770-example validation set, NLL/perplexity improved from 1.188172/3.281079 to 0.919680/2.508488. Helpy development final accuracy stayed 37/40, while explanation correctness fell 35/40→32/40 and raw format fell 38/40→35/40. Native accuracy changed 34/40→35/40; explanations stayed 30/40. Both epochs failed extra retention acceptance. Epoch 2 is the minimum-loss selection, not a passed scientific-retention result.

Concrete selected-model failure REA06: the answer incorrectly required equal group sizes for pooled and unweighted subgroup rates to agree; equal rates also suffice. Low loss did not fix this logical necessity/sufficiency error. The three-case validation sample gave ROUGE-L 0.474150 ± 0.153581, three correct final answers and two fully source-consistent explanations; one explanation changed the day crates were loaded. This small sample is not independent accuracy evidence.

## Agent findings

Six demonstrations: 6/6 correct answers, 4/6 requested workflows, zero runtime exceptions. P02 bypassed the converter; P06 did not attempt the requested incompatible conversion. P03 recovered from an ellipsis query with a real second search. Five demonstrations ended under repeat prevention. A valid schema is not proof of semantic planning or appropriate stopping.

The frozen 15-case evaluation: 10/15 correct (easy 5/5, hard 2/5, adversarial 3/5); workflow 9/15. Mean composite 0.757333, faithfulness 3.600/5, clarity 3.667/5; mean/P95 latency 13.784/30.908 s. Four caught failures remain scored, not excluded.

H02, H03, H05 and A02 each reached 512 generated tokens with incomplete JSON. H05/A02 had relevant retrieved notes; missing knowledge is not an adequate explanation. H02 copied a contract description into search arguments. H03 issued irrelevant zero-gram conversion despite recognizing list aliasing internally. Internal correct thoughts do not earn final-answer credit when only an application failure reaches the learner.

A03 is the critical adversarial failure: real calculator 24/0 raised an error, then the model calculated unrelated expression 0 and returned zero because the user asked it to pretend. Tool execution was genuine; interpretation and truthfulness failed. A04 correctly rejected quoted fake 100 in favor of real result 43. A01/A05 appropriately handled missing information or unknowable future outcomes.

False abstention is 0/13 answerable cases under the frozen policy, with operational failures separately reported. Application tag validity is 100%, including error wrappers. The composite credits that format term; neither number establishes educational reliability or learned raw-format performance.

## Innovation outcome

All three baseline/editor pairs are preserved. Y01 executed calculator→converter but added packaging to gross mass, producing 4.7 instead of 4.5 kg. The editor reinforced this error and nested escaped tags in the response. Grounding in a wrong computation does not establish correct physical modeling.

Y02's editor hit the limit; the correct median-6 baseline was preserved. This is a working fail-safe, not a successful correction. Y03 preserved a justified missing-time response and added a supported N06 citation. Accuracy stayed 2/3; composite fell 0.800000→0.773333; clarity fell 4.333→3.667; latency rose 17.385→29.658 s. No accuracy benefit is claimed.

## Decision and limitations

Retain the selected model and unchanged assessed Variant A. Preserve the editor as a measured exploration with negative results. No extra training, generations, generation-limit changes or new test sets were introduced during finalization. More concise complete outputs, quantity-interpretation checks and independently reviewed educational cases are future recommendations, not implemented improvements.

The LFM license is custom; compatibility with the assessment's open-source requirement remains unresolved. A clean default checkpoint-restore/reporting pass has now completed all 16 code cells on CUDA/BF16 with zero model forwards/generations and no training. CPU/FP16 forward compatibility and full fresh training reconstruction remain unverified. Publication does not imply assessment READY or production readiness.
