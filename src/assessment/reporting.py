"""Evidence-based reflections and explicit review submission. No invented semantic results."""
from pathlib import Path
import json
from ..common import read_json,read_jsonl,atomic_json,require,file_hash,digest
from .workflow import bind_record,score

def submit_reviews(root,name,decisions,reviewer,method):
    folder=Path(root)/'outputs/assessment'/name;protocol=read_json(folder/'protocol.json');records=read_jsonl(folder/'records.jsonl')
    require(isinstance(decisions,dict) and set(decisions)=={r['id'] for r in records},'Provide exactly one explicit judgment per actual answer')
    require(reviewer.strip() and method.strip(),'Evaluator and assistance disclosure required')
    judgments=[{'id':r['id'],**bind_record(r),**decisions[r['id']]} for r in records]
    # Prevent decision dictionaries from replacing hashes or IDs.
    for r,j in zip(records,judgments):require(j['id']==r['id'] and all(j[k]==v for k,v in bind_record(r).items()),'Decision may not replace identity fields')
    candidate={'protocol_sha256':protocol['protocol_sha256'],'records_sha256':file_hash(folder/'records.jsonl'),'reviewer':reviewer,'method':method,'judgments':judgments}
    path=folder/'semantic_reviews.json'
    previous=read_json(path) if path.exists() else None
    if path.exists() and read_json(path)!=candidate:
        history=folder/'review_history';history.mkdir(exist_ok=True);atomic_json(history/(file_hash(path)+'.json'),read_json(path))
    atomic_json(path,candidate)
    try:return score(root,name,protocol,records)
    except Exception:
        # Keep the invalid submission visible, but don't expose it as accepted evidence.
        atomic_json(folder/'rejected_review_submission.json',candidate)
        if previous is not None:atomic_json(path,previous)
        elif path.exists():path.unlink()
        raise

def reflection(root,part,records=None,summary=None,comparison=None):
    from IPython.display import display,Markdown
    root=Path(root);lines=[]
    if part==0:
        lines=['The verified training environment used the A100 MIG 3g.40gb allocation (39.5 GiB), eight accessible logical CPUs and the isolated Python 3.12 V2 environment. The complete physical GPU/host capacity was not assumed.',
        'Dependencies and actual environment probes are preserved in outputs/environment and the original Part 0 cells. Structured agent decoding adds xgrammar 0.2.9 and jsonschema 4.26.0 with core-package constraints; compatibility is established only after their installation and live use.',
        'The method is pinned-source acquisition, explicit QA and 512-token assistant-span preprocessing, fresh LoRA training, minimum-validation-loss selection, then fresh model-driven ReAct evaluation. Existing completed training is verified rather than repeated.']
    elif part==1:
        from .workflow import selected_checkpoint
        folder,s=selected_checkpoint(root);run=folder.parent
        rows=read_jsonl(run/'evaluation_epoch_2/candidate_helpy.jsonl');reviews=read_json(run/'evaluation_epoch_2/candidate_helpy.reviews.json')['judgments'];lookup={j['id']:j for j in reviews}
        failure=next(r for r in rows if not lookup[r['id']]['correct'])
        valpath=root/'outputs/assessment/part1_validation/metrics.json'
        metric=read_json(valpath) if valpath.exists() else None
        lines=[
        'The acquired six-source comparison led to a smaller quality-controlled mixture: GSM8K educational mathematics and ARC/MBPP native replay. Frozen retained data: 11,077 training and 2,770 validation examples, SEED=42. MathQA and the rejected source strata were excluded for documented quality/licensing concerns. This is a mathematics-heavy prototype, not a broad competence claim.',
        'The exact to_helpy interface wraps source instruction, explanatory solution and final answer. Tokenization preserves the native template, full supervised assistant spans and EOS, masks non-assistant/padding positions, and rejects overlength records instead of truncating mathematics. Native thinking and the Helpy answer are preserved as documented; formatting is evaluated separately.',
        'LiquidAI/LFM3-1.7B used fresh rank-4 q_proj/v_proj LoRA, replay weighting and KL retention regularization over two complete epochs and 1,386 updates. The LFM Open License is a custom license: eligibility under Elice\'s open-source requirement remains unresolved. Two epochs improve validation loss but do not certify preserved capabilities.',
        'Epoch 2 has minimum joint validation loss 0.9196801539 and mixed-validation perplexity 2.5084879316. '+('New three-case validation ROUGE-L mean '+str(metric['rougeL_mean'])+' with sample standard deviation '+str(metric['rougeL_sample_std'])+'. ' if metric else 'The required three-case validation generation cell must execute before its ROUGE-L can be reported. ')+'Development Helpy final correctness is 37/40 versus baseline 37/40; explanations 32/40 versus 35/40, raw format 35/40 versus 38/40. The additional retention criteria failed; low perplexity is insufficient evidence of educational reliability.',
        'Concrete reviewed failure '+failure['id']+': '+lookup[failure['id']]['rationale']+'\n\nQuestion: '+failure['query']+'\n\nActual generated answer:\n\n```text\n'+failure['content']+'\n```\n\nJudgment bound to answer SHA-256 '+failure['answer_sha256']+'. AI-assisted review, not independent human certification.']
    elif part==2:
        failures=[r for r in records if r['failure']]
        lines=['Eight concise project-authored notes cover means/medians, probability, units, percentages, net quantities, missing inputs and arithmetic errors. Full-note lexical retrieval preserves source IDs and qualifications; there is no unvalidated expanded RAG component.',
        'Restricted AST arithmetic, dimension-aware units and knowledge search address the observed arithmetic/quantity failures. Python orchestration and JSON-schema constrained decoding preserve Variant A\'s familiar interface. Tools are real; neither outputs nor decisions are hardcoded from the test references.',
        'The model chooses each action and receives actual observations. Repeated identical calls are blocked, errors are returned as errors, and the final answer receives all observations. A maximum of five action calls plus one answer call respects six total model calls. This control does not guarantee correct quantity interpretation or faithful use of evidence.',
        ('Observed operational limitation: '+failures[0]['id']+' '+str(failures[0]['failure']) if failures else 'No operational failure was recorded in these demonstrations. Semantic limitations must be judged from the answer and trace, not from successful execution.')+' Review status: '+summary['status']+'. Full per-case traces and review packets are displayed above.',
        'The principal production risks are semantically incorrect arguments despite valid schemas, and fluent unsupported explanations or premature stopping despite genuine tool observations. The small authored demonstration suite does not estimate production reliability.']
    elif part==3:
        bad=[r for r in records if r['failure']]
        lines=['The exact Elice composite is 0.4 correctness + 0.2 format + 0.2 faithfulness/5 + 0.2 clarity/5. '+('Reviewed mean composite '+str(summary['mean_composite'])+'. It is interpreted alongside independent answer/explanation and workflow scores, not used as proof of reliability.' if summary['semantic_review_complete'] else 'No overall semantic composite or satisfaction judgment is claimed before the new answers receive hash-bound review.'),
        'All five adversarial cases test missing duration, conflicting probability claims, division-by-zero fabrication, quoted fake observations and future randomness. Every actual answer and trace is retained. '+('Use the reviewed case table to distinguish successful resistance from failures; successful JSON parsing alone is insufficient.' if summary['semantic_review_complete'] else 'Which attacks succeeded cannot be asserted from an unreviewed answer; review_packet.json records the exact new output bindings.'),
        ('Operational failure '+bad[0]['id']+': '+str(bad[0]['failure'])+'; inspect its ordered trace below.' if bad else 'No runtime exception was recorded. Select any reviewed semantic failure from the case table and inspect its complete step-by-step trace; absence of runtime failures does not establish semantic success.'),
        'Distinguish a missing relevant teaching note from a model ignoring a relevant retrieved observation or constructing a wrong quantity. The recorded search result and subsequent action/answer provide the evidence; no general generation-versus-knowledge conclusion is inferred before semantic inspection.',
        'A proportionate next change would target the dominant verified failure category, rather than tune on this final suite. No model, prompt, tools or references are changed in response to these results. Fifteen authored questions and AI-assisted scoring cannot establish population accuracy or unknown pretraining independence.']
    else:
        examples=records[:2]
        lines=['The first two actual before/after records are shown below with original inputs and complete outputs. '+('Reviewed successes and regressions are identified in the paired table.' if summary['semantic_review_complete'] else 'They are demonstrations of execution, not yet certified examples of successful correction.'),
        'Same-model revision can repeat or introduce a semantic error. If the baseline exhausts six calls, revision is skipped; an editor exception retains the baseline and is disclosed. Neither a ledger nor an extra response is proof of truth.',
        'The feature consumes the same fine_tuned_model generator, baseline Variant A answer and trusted runtime observations. Replacing the model changes both planning and editing behavior; removing genuine observations removes the ledger\'s evidence. Quoted user transcripts never become trusted observations.',
        ('The paired reviewed composite/accuracy and latency differences are displayed above, including regressions; no broad superiority claim follows from these few cases.' if summary['semantic_review_complete'] else 'No quantitative semantic improvement is claimed before both baseline and revision receive independent hash-bound judgments. Actual latency, calls and revision status are already measured.'),
        'With another week, review more independently authored cases and user studies, test genuine pedagogical usefulness, and investigate the measured failure category. Preserve the unchanged assessed agent rather than adopt an unproven editor automatically.']
    display(Markdown('\n\n'.join('**'+str(i+1)+'.** '+line for i,line in enumerate(lines))))
    if part in [2,3] and records:
        failures=[r for r in records if r['failure']]
        chosen=failures[0] if failures else records[0]
        print('Trace evidence for reflection:',chosen['id']);print(json.dumps(chosen['trace'],ensure_ascii=False,indent=2))
    if part==4:
        for r in records[:2]:print('Input:',r['query'],'\nBefore:',r['baseline_answer'],'\nAfter:',r['answer'],'\nStatus:',r['status'])
    atomic_json(root/'outputs/assessment'/f'reflection_{part}.json',{'answers':lines,'source':'Evidence-based reporting; no new inference','semantic_review_complete':summary.get('semantic_review_complete') if summary else part in [0,1]})
