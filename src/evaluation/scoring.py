"""Hash-bound semantic review, paired effects and conservative predeclared gates."""
from pathlib import Path
from collections import defaultdict
import math,statistics
from ..common import atomic_json,digest,file_hash,read_json,read_jsonl,require

def reviewed(records,review_path):
    packet=read_json(review_path);judgments={r['id']:r for r in packet['judgments']};out=[]
    require(len(judgments)==len(packet['judgments']),'Duplicate semantic review IDs.')
    require(set(judgments)=={r['id'] for r in records},'Review coverage differs from the complete generation set.')
    for row in records:
        j=judgments.get(row['id'],{});require(j.get('answer_sha256')==row['answer_sha256'],'Review missing or stale: '+row['id'])
        require(j.get('record_sha256')==digest(row) and j.get('raw_generation_sha256')==row.get('raw_generation_sha256'),'Review does not bind to the exact raw generation/record.')
        require(all(type(j.get(k)) is bool for k in ['correct','explanation_correct','instruction_following']),'Unfinished correctness/instruction judgments.')
        require(all(type(j.get(k)) in [int,float] and 1<=j[k]<=5 for k in ['faithfulness','clarity']),'Invalid faithfulness/clarity scores.')
        require(j.get('reviewer') and j.get('method') and j.get('rationale'),'Declare evaluator identity/method and concrete evidence.')
        require(not row['operational_failure'] or not j['correct'],'Operational nonanswer cannot be correct.')
        if row.get('deterministic_verification',{}).get('proposed_correct') is False and j['correct']:
            require(j.get('override_reason'),'Explain any semantic override of a failed deterministic check with concrete evidence.')
        out.append(dict(row,judgment=j))
    return out

def summarize(records):
    require(records,'No evaluated records.')
    from rouge_score import rouge_scorer
    scorer=rouge_scorer.RougeScorer(['rougeL'],use_stemmer=True)
    scores=[scorer.score(r['reference'],r['content'])['rougeL'].fmeasure for r in records]
    return {'n':len(records),'correct':sum(r['judgment']['correct'] for r in records),'explanation_correct':sum(r['judgment']['explanation_correct'] for r in records),'instruction_following':sum(r['judgment']['instruction_following'] for r in records),'raw_format_ok':sum(r['raw_helpy_format_ok'] for r in records),'faithfulness_mean':statistics.mean(r['judgment']['faithfulness'] for r in records),'clarity_mean':statistics.mean(r['judgment']['clarity'] for r in records),'rouge_l_mean':statistics.mean(scores),'rouge_l_sample_sd':statistics.stdev(scores) if len(scores)>1 else None,'mean_latency_s':statistics.mean(r['latency_s'] for r in records),'p95_latency_s_nearest_rank':sorted(r['latency_s'] for r in records)[math.ceil(.95*len(records))-1],'mean_generated_tokens':statistics.mean(r['generated_tokens'] for r in records),'operational_failures':sum(r['operational_failure'] for r in records),'generation_limit_hits':sum(r['termination_reason']=='generation_limit' for r in records)}

def paired_gate(baseline,candidate,protocol,condition):
    import numpy as np
    base={r['id']:r for r in baseline};cand={r['id']:r for r in candidate};require(base.keys()==cand.keys(),'Paired case coverage differs; never exclude failed cases.')
    for key in base:require(base[key]['query']==cand[key]['query'] and base[key]['condition']==cand[key]['condition'],'Paired prompts/conditions differ.')
    results=[];rng=np.random.default_rng(protocol['seed'])
    for category in protocol['categories']:
        ids=sorted(k for k,r in base.items() if r['category']==category);require(len(ids)>=protocol['minimum_per_category']['development_suite'],'Development gate undersized.')
        for metric in ['correct','explanation_correct','instruction_following','faithfulness','clarity']:
            scale=5. if metric in ['faithfulness','clarity'] else 1.
            diffs=np.array([(float(cand[k]['judgment'][metric])-float(base[k]['judgment'][metric]))/scale for k in ids]);boot=np.mean(rng.choice(diffs,(protocol['bootstrap_resamples'],len(diffs)),replace=True),axis=1);lo,hi=np.quantile(boot,[.025,.975]);margin=protocol['noninferiority_margins'][category]
            results.append({'category':category,'metric':metric,'n':len(ids),'baseline':sum(base[k]['judgment'][metric] for k in ids),'candidate':sum(cand[k]['judgment'][metric] for k in ids),'gains':int((diffs>0).sum()),'regressions':int((diffs<0).sum()),'paired_difference':float(diffs.mean()),'paired_bootstrap_95_interval':[float(lo),float(hi)],'margin':margin,'passed':bool(diffs.mean()>=-margin and lo>=-margin)})
    critical=[k for k in base if base[k].get('critical') and base[k]['judgment']['correct'] and not cand[k]['judgment']['correct']]
    b=summarize(baseline);c=summarize(candidate);format_rate=c['raw_format_ok']/c['n']
    # Ordinary/native prompting is a retention condition, not a Helpy-format task.
    format_pass=condition!='helpy' or format_rate>=protocol['minimum_helpy_format_rate']
    operational_pass=c['operational_failures']<=b['operational_failures']
    useful=c['correct']>b['correct'] or c['explanation_correct']>b['explanation_correct'] or (condition=='helpy' and c['raw_format_ok']>b['raw_format_ok'])
    return {'condition':condition,'passed':all(r['passed'] for r in results) and not critical and format_pass and operational_pass,'useful_improvement':useful,'critical_regressions':critical,'format_pass':format_pass,'operational_pass':operational_pass,'baseline':b,'candidate':c,'comparisons':results,'uncertainty_limitations':'Paired percentile bootstrap is descriptive; small development suites and multiple domain gates do not certify preservation of all capabilities or independent generalization.'}
