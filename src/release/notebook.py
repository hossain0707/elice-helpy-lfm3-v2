"""Readable report cells for actual recorded V2 evidence; no inference at import."""
from pathlib import Path
import html,json,sys,statistics,subprocess,os,platform,hashlib
from IPython.display import display,HTML,Markdown,Image
from ..common import read_json,read_jsonl,require,file_hash
from ..evaluation.reporting import table
from . import runtime

def environment(root):
    import importlib.metadata
    recorded=read_json(Path(root)/'evidence/environment_manifest.json')
    print('Recorded training environment:');print(json.dumps({k:recorded[k] for k in ['python','accessible_cpus','gpus','torch_cuda_version','bf16_supported']},indent=2))
    print('Current report/execution interpreter:',sys.version.split()[0],platform.system())
    expected={'torch':'2.8.0','transformers':'5.23.0','peft':'0.21.3','numpy':'1.26.4','xgrammar':'0.2.9','jsonschema':'4.26.0'}
    current=[]
    for name,v in expected.items():
        try:actual=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:actual='not installed in this interpreter'
        current.append({'package':name,'recorded_required_version':v,'current_version':actual})
    table(current)
    print('Install pinned requirements in an isolated Python 3.12 environment as documented; no installation or training starts by opening this notebook.')

def candidates(root):
    sources=read_json(Path(root)/'configs/datasets.json')['sources'];counts=read_json(Path(root)/'evidence/dataset_resource_measurements.json')['train']['by_source']
    reasons={'openai/gsm8k':'Selected: grade-school mathematics with explicit final answers; ambiguity/arithmetic/overlap review still necessary.','allenai/math_qa':'Rejected after comparison: reviewed intermediate-calculation/unit problems; source-wide error rate not inferred.','nvidia/OpenMathInstruct-2':'Selected reviewed short mathematical strata; generated augmented_math excluded under documented quality policy.','AI-MO/NuminaMath-1.5':'Selected reviewed complete short solutions; olympiads stratum excluded; mixed-source provenance caveats retained.','allenai/ai2_arc':'Selected native science replay; source supplies answers, not invented reasoning.','google-research-datasets/mbpp':'Selected native programming replay with supplied-test verification in WASI; small sample and limited test coverage.'}
    rows=[{'dataset':s['id'],'url':'https://huggingface.co/datasets/'+s['id'],'revision':s['revision'],'training_examples':counts.get(s['id'],0),'decision':reasons[s['id']]} for s in sources]
    table(rows);return rows

def quality(root):
    q=read_json(Path(root)/'evidence/quality_report.json');m=read_json(Path(root)/'evidence/dataset_manifest.json')
    table([{'quality_operation':k,'record_count':v} for k,v in q['counts'].items()]);table([{'seed':42,'max_length':512,'train':m['train'],'validation':m['validation'],'retained':m['retained'],'overlength_excluded':m['overlength_excluded'],'shared_template_groups':read_json(Path(root)/'evidence/token_lengths.json')['shared_template_groups']}])
    print('Actual source-quality decisions include exclusion of the ambiguous peanut schedule (gsm8k:5239) and reviewed source inconsistencies. Grouping is number-masked lexical comparison, not proof of exhaustive semantic independence.')
    print('The final partition was materialized after complete tokenizer-based length eligibility; grouping prevents known template families crossing the split.')
    return runtime.data_charts(root)

def formatted_examples(root,to_helpy):
    import re
    rows=read_jsonl(Path(root)/'evaluation/part1_validation/records.jsonl')
    for r in rows:
        a=re.search(r'<reasoning>([\s\S]*?)</reasoning>\s*<response>([\s\S]*?)</response>',r['reference'])
        require(a is not None,'Malformed reference target')
        print(to_helpy(r['query'],a[1].strip(),a[2].strip()));print('\n'+'-'*50)

def preprocessing(root):
    m=read_json(Path(root)/'evidence/dataset_manifest.json')
    table([{'invariant':'Seed / complete serialized limit','evidence':'42 / 512 tokens'}, {'invariant':'No silent truncation','evidence':str(m['overlength_excluded'])+' overlength exclusions'}, {'invariant':'Assistant-only labels','evidence':'Native prompt and padding positions -100; complete supervised assistant spans/EOS checked by src/data/tokenization.py'}, {'invariant':'Preserved response boundaries','evidence':'Exact tokenizer/template SHA-256 '+m['template_sha256']}, {'invariant':'Training / validation file SHA-256','evidence':m['train_sha256']+' / '+m['validation_sha256']}])
    print('Native science/code replay keeps supplied answers; missing thought traces are not fabricated. Mathematical explanations/units and required tags remain intact in retained examples.')

def training(root):
    cfg=read_json(Path(root)/'configs/training.json')
    table([{'parameter':k,'value':v} for k,v in {'LoRA':cfg['lora'],'loss':cfg['loss'],'training':cfg['training'],'actual_optimizer_updates':1386,'completed_epochs':2,'actual_training_examples_per_epoch':11077,'example_presentations':22154}.items()])
    print('Recorded execution: epoch 2 selected by minimum joint validation loss. Frozen extra capability-retention criteria failed and are not relabeled as passed. Training is not rerun by this presentation cell.')
    return runtime.training_charts(root)

def validation(root):
    from rouge_score.rouge_scorer import RougeScorer
    rows=read_jsonl(Path(root)/'evaluation/part1_validation/records.jsonl');metrics=read_json(Path(root)/'evaluation/part1_validation/metrics.json')
    scorer=RougeScorer(['rougeL'],use_stemmer=True);values=[]
    for r in rows:
        assert hashlib.sha256(r['content'].encode()).hexdigest()==r['answer_sha256']
        values.append(scorer.score(r['reference'],r['content'])['rougeL'].fmeasure)
        display(Markdown('**Recorded validation instruction:** '+r['query']))
        print('Expected final answer:',r['expected_final_answer']);print('Expected explanation/target:',r['reference']);print('Actual recorded generated output:',r['content']);print('Answer SHA-256:',r['answer_sha256'])
    assert abs(statistics.mean(values)-metrics['rougeL_mean'])<1e-12
    assert abs(statistics.stdev(values)-metrics['rougeL_sample_std'])<1e-12
    print(json.dumps(metrics,indent=2))
    comparison=read_json(Path(root)/'evaluation/development_comparison.json')
    table(comparison['summary'],['model','condition','n','correct','explanation_correct','raw_format_ok','rouge_l_mean','rouge_l_sample_sd','mean_latency_s'])
    print('40-case development judgments are AI-assisted and hash-bound, not independent human certification. Three new validation finals are correct; one explanation changes the day crates were loaded. Raw-model formatting is distinct from application serialization.')
    display(Image(filename=str(Path(root)/'docs/figures/model_comparison.png')))
    return rows,metrics

def demonstrations(root,name):
    rows,data=runtime.recorded(root,name);cases={c['id']:c for c in read_json(Path(root)/'evaluation'/name/'protocol.json')['cases']}
    print('ACTUAL RECORDED V2 MODEL EXECUTION — not a fresh run. All successes and failures retained.')
    for r in rows:
        c=cases[r['id']];display(Markdown('### '+r['id']+'\n\n**Question:** '+c['query']+'\n\n**Reference:** '+c['reference']))
        print(r['answer']);print('Calls:',r['model_calls'],'Actual latency:',r['latency_s'],'Operational error:',r['failure'])
        trace=html.escape(json.dumps(r['trace'],ensure_ascii=False,indent=2))
        display(HTML('<details><summary>Complete actual execution trace</summary><pre style="white-space:pre-wrap">'+trace+'</pre></details>'))
        print('Answer SHA-256:',r['answer_sha256'])
    return rows,data

def suite(root):
    p=read_json(Path(root)/'evaluation/part3/protocol.json');cases=p['cases'];table(cases,['id','difficulty','domain','query','reference','failure_hypothesis','workflow_criterion'])
    print('Frozen original protocol SHA-256:',p['protocol_sha256']);print('References/rubric were frozen before original inference. No agent changes were made against these results. Exact overlap checks do not exclude semantic paraphrases or unknown pretraining contamination.')
    return [c for c in cases if c['difficulty']!='adversarial'],[c for c in cases if c['difficulty']=='adversarial']

def innovation(root):
    before,b=runtime.recorded(root,'part4_baseline');after,a=runtime.recorded(root,'part4');old={r['id']:r for r in before};out=[]
    for r in after:
        display(Markdown('### '+r['id']+' — recorded before/after'))
        print('Input:',r['query']);print('Baseline:',r['baseline_answer']);print('After:',r['answer']);print('Revision status:',r['status'],'Combined calls:',r['model_calls'],'Editor error:',r.get('revision_error'))
        display(HTML('<details><summary>Full baseline and revision evidence trace</summary><pre style="white-space:pre-wrap">'+html.escape(json.dumps(r['trace'],ensure_ascii=False,indent=2))+'</pre></details>'))
        out.append({'id':r['id'],'baseline_correct':next(x['correct'] for x in b['results'] if x['id']==r['id']),'after_correct':next(x['correct'] for x in a['results'] if x['id']==r['id']),'status':r['status'],'baseline_latency_s':old[r['id']]['latency_s'],'total_revision_latency_s':r['latency_s']})
    table(out);print('Accuracy unchanged 2/3; composite 0.800000 -> 0.773333; mean latency 17.385 -> 29.658 seconds. The failed editor kept a correct baseline, not a successful correction. No quantitative semantic benefit claimed.')
    display(Image(filename=str(Path(root)/'docs/figures/innovation.png')))
    return before,after,out
