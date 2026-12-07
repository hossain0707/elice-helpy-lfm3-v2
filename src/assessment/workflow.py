"""Assessment orchestration. Completed training is immutable; new inference is explicit."""
from pathlib import Path
import hashlib, json, math, os, re, statistics, time, shutil
from ..common import atomic_json, digest, file_hash, read_json, read_jsonl, require, inside
from .agent import format_ok

def prepare_dependencies(root):
    import importlib.metadata, subprocess, sys
    pins={'xgrammar':'0.2.9','jsonschema':'4.26.0'}; missing=[]
    for p,v in pins.items():
        try: actual=importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError: missing.append(p+'=='+v); continue
        require(actual==v,f'{p}=={v} required; found {actual}. Use the isolated V2 environment.')
    if missing:
        core=['torch','numpy','transformers','peft','accelerate']
        constraints=Path(root)/'configs/assessment_install_constraints.txt'
        constraints.write_text('\n'.join(p+'=='+importlib.metadata.version(p) for p in core)+'\n',encoding='utf-8')
        subprocess.check_call([sys.executable,'-m','pip','install','-c',str(constraints),*missing])
    subprocess.check_call([sys.executable,'-m','pip','check'])
    versions={p:importlib.metadata.version(p) for p in pins}
    atomic_json(Path(root)/'outputs/assessment/dependencies.json',versions)
    return versions

def selected_checkpoint(root):
    from ..training.checkpoints import verify
    root=Path(root); pointer=read_json(root/'outputs/runs/full_active.json'); run=inside(root,pointer['run'])
    epochs=[read_json(p) for p in sorted(run.glob('epoch_*.json')) if re.fullmatch(r'epoch_\d+\.json',p.name)]
    require(len(epochs)>=2 and {1,2}<={r['epoch'] for r in epochs},'Two completed epochs required; training is never started by loading.')
    for e in epochs:
        require(math.isfinite(e['validation_loss']),'Nonfinite validation loss')
        m=verify(run/e['checkpoint'],pointer['identity'])
        require(m['state']['global_step']>0,'Missing optimizer updates')
    selected=min(epochs,key=lambda x:(x['validation_loss'],x['epoch']))
    folder=run/selected['checkpoint']; manifest=verify(folder,pointer['identity'])
    validation=read_json(run/f"evaluation_epoch_{selected['epoch']}"/'validation.json')
    require(validation['checkpoint']==folder.name and abs(validation['assistant_token_nll']-selected['validation_loss'])<1e-12,'Validation evidence mismatch')
    report={'checkpoint':str(folder.relative_to(root)).replace('\\','/'),'manifest_sha256':file_hash(folder/'manifest.json'),
        'epoch':selected['epoch'],'criterion':'minimum joint validation loss among complete epochs',
        'validation':validation,'retention_gate_passed':selected.get('retention_passed'),
        'notice':'Original Elice minimum-validation-loss selection is distinct from failed additional capability-retention acceptance. No scientific failure has been relabeled.'}
    atomic_json(root/'outputs/assessment/selected_checkpoint.json',report)
    return folder,report

def load_selected(root,cfg):
    """Inference only. Verify every file first; never load recovery pickle or start training."""
    folder,report=selected_checkpoint(root)
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import PeftModel
    from ..training.model import base_path
    requested=os.environ.get('HELPY_DEVICE','auto')
    require(requested in ['auto','cuda','cpu'],'HELPY_DEVICE must be auto, cuda or cpu')
    cuda=torch.cuda.is_available() and requested!='cpu'
    require(requested!='cuda' or cuda,'CUDA requested but unavailable')
    device='cuda' if cuda else 'cpu'
    dtype=torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16 if cuda else torch.float32
    if not cuda:
        import psutil
        require(psutil.virtual_memory().available>12*2**30,'CPU fallback requires at least 12 GiB available RAM; no training fallback')
    base=AutoModelForCausalLM.from_pretrained(str(base_path(root,cfg)),local_files_only=True,trust_remote_code=True,dtype=dtype,attn_implementation='eager').to(device)
    model=PeftModel.from_pretrained(base,str(folder),is_trainable=False);model.eval()
    tok=AutoTokenizer.from_pretrained(str(folder),local_files_only=True,trust_remote_code=False)
    report={**report,'device':device,'dtype':str(dtype),'inference_compatibility':'Loading succeeded; agent execution is verified separately'}
    atomic_json(Path(root)/'outputs/assessment/loaded_model.json',report)
    return model,tok,report

def export_selected(root):
    folder,report=selected_checkpoint(root); target=Path(root)/'models/selected_adapter';target.mkdir(parents=True,exist_ok=True)
    source=read_json(folder/'manifest.json')['files']; manifest={}
    allowed=set(source)-{'recovery.pt'}|{'integrity_manifest.json'}
    require(all(p.is_file() and p.name in allowed for p in target.iterdir()),'Unexpected files in selected_adapter; preserve and inspect before export')
    for name,h in source.items():
        if name=='recovery.pt':continue
        destination=target/name
        if destination.exists():require(file_hash(destination)==h,'Existing exported adapter changed; preserve and investigate')
        else:shutil.copy2(folder/name,destination)
        require(file_hash(destination)==h,'Export hash mismatch');manifest[name]=h
    atomic_json(target/'integrity_manifest.json',{'selected':report,'files':manifest,'base_model_not_included':True})
    return {'folder':str(target.relative_to(root)),'files':manifest,'notice':'Local export only; no upload'}

def freeze(root,name,cases,metadata):
    root=Path(root); path=root/'outputs/assessment'/name/'protocol.json'
    ids=[c['id'] for c in cases];require(len(ids)==len(set(ids)),'Duplicate case IDs')
    record={'cases':cases,'metadata':metadata,'protocol_sha256':digest({'cases':cases,'metadata':metadata})}
    if path.exists():require(read_json(path)==record,'Frozen protocol changed. Preserve results and choose a new explicit version.')
    else:atomic_json(path,record)
    return record

def bind_record(record):
    return {'answer_sha256':hashlib.sha256(record['answer'].encode()).hexdigest(),
        'raw_generation_sha256':[hashlib.sha256(g['raw'].encode()).hexdigest() for g in record.get('generations',[])],
        'record_sha256':digest(record)}

def run_suite(root,name,protocol,agent):
    """Resume only exact protocol/model/tool/source identities. Persist each actual run."""
    root=Path(root);folder=root/'outputs/assessment'/name;folder.mkdir(parents=True,exist_ok=True)
    sources={p.name:file_hash(p) for p in (root/'src/assessment').glob('*.py')}
    selected=read_json(root/'outputs/assessment/selected_checkpoint.json')
    from .tools import knowledge_fingerprint
    identity=digest({'protocol':protocol,'checkpoint':selected['manifest_sha256'],'sources':sources,'knowledge':knowledge_fingerprint(),'max_calls':6,'max_new_tokens':512,'do_sample':False})
    path=folder/'records.jsonl';records=read_jsonl(path) if path.exists() else []
    require(len({r['id'] for r in records})==len(records),'Duplicate saved run')
    require(all(r['execution_identity']==identity for r in records),'Saved runs have a different checkpoint/protocol/implementation; do not overwrite')
    require({r['id'] for r in records}<={c['id'] for c in protocol['cases']},'Unexpected saved cases')
    for r in records:
        require(r['answer_sha256']==hashlib.sha256(r['answer'].encode()).hexdigest(),'Saved answer hash mismatch')
        require(r.get('execution_record_sha256')==digest({k:v for k,v in r.items() if k!='execution_record_sha256'}),'Saved record integrity mismatch')
        for g in r['generations']:require(g['raw_sha256']==hashlib.sha256(g['raw'].encode()).hexdigest(),'Saved raw generation mismatch')
    done={r['id'] for r in records}
    for case in protocol['cases']:
        if case['id'] in done:continue
        import psutil
        process=psutil.Process();started=time.process_time()
        import torch
        if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
        record=agent.run(case['query'],print_trace=False)
        require(record['model_calls']<=6,'Model-call budget exceeded')
        record.update(id=case['id'],execution_identity=identity,protocol_sha256=protocol['protocol_sha256'],
            answer_sha256=hashlib.sha256(record['answer'].encode()).hexdigest(),
            resources={'cpu_seconds':time.process_time()-started,'process_rss_bytes':process.memory_info().rss,
            'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
            'peak_gpu_reserved_bytes':torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0})
        record['execution_record_sha256']=digest(record)
        with path.open('a',encoding='utf-8') as stream:stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
        records.append(record);print('Completed',name,case['id'],'calls',record['model_calls'],'failure',bool(record['failure']))
    require(len(records)==len(protocol['cases']),'Incomplete execution')
    packet={'protocol_sha256':protocol['protocol_sha256'],'records_sha256':file_hash(path),'review_instructions':'Inspect full answer AND trace. Save completed judgments in semantic_reviews.json. Do not reuse older scores.',
        'judgments':[{'id':r['id'],**bind_record(r),'correct':None,'explanation_correct':None,'faithfulness':None,'clarity':None,'abstained':None,'workflow_ok':None,'rationale':None} for r in records]}
    atomic_json(folder/'review_packet.json',packet)
    return records

def show_records(records,cases):
    from IPython.display import display,Markdown
    lookup={c['id']:c for c in cases}
    for r in records:
        c=lookup[r['id']];display(Markdown(f"### {r['id']}\n\n**Question:** {c['query']}\n\n**Reference:** {c['reference']}"))
        print('Actual answer:\n'+r['answer'])
        print('Model calls:',r['model_calls'],'Latency:',round(r['latency_s'],3),'Failure:',r['failure'])
        print('Complete execution trace:');print(json.dumps(r['trace'],ensure_ascii=False,indent=2))

def score(root,name,protocol,records):
    """Full semantic judgments require an explicit hash-bound review; never infer correctness from keywords."""
    folder=Path(root)/'outputs/assessment'/name;path=folder/'semantic_reviews.json'
    reviews=read_json(path) if path.exists() else None
    if reviews is not None:
        require(reviews['protocol_sha256']==protocol['protocol_sha256'],'Review protocol mismatch')
        require(reviews['records_sha256']==file_hash(folder/'records.jsonl'),'Review records mismatch')
        require(reviews.get('reviewer') and reviews.get('method'),'Disclose evaluator and assistance')
        judgments={r['id']:r for r in reviews['judgments']}
        require(len(judgments)==len(records)==len(reviews['judgments']),'Review coverage mismatch')
    else:judgments={}
    cases={c['id']:c for c in protocol['cases']};results=[]
    for r in records:
        c=cases[r['id']];j=judgments.get(r['id'])
        if j:
            require(all(j.get(k)==v for k,v in bind_record(r).items()),'Judgment hash mismatch: '+r['id'])
            require(all(type(j.get(k)) is bool for k in ['correct','explanation_correct','abstained','workflow_ok']),'Incomplete semantic booleans')
            require(all(type(j.get(k)) is int and 1<=j[k]<=5 for k in ['faithfulness','clarity']),'Scores must be integer 1-5')
            require(isinstance(j.get('rationale'),str) and j['rationale'].strip(),'Review rationale required')
            if r['failure'] and r.get('status')!='revision_failed_baseline_retained':require(not j['correct'] and not j['workflow_ok'] and j['faithfulness']==1,'Application failure answer cannot be scored successful')
            judgment={k:j[k] for k in ['correct','explanation_correct','faithfulness','clarity','abstained','workflow_ok','rationale']}
        else:
            # These deliberately conservative proxies are NOT semantic judgments or final assessment scores.
            content=re.sub('<[^>]+>',' ',r['answer']).casefold()
            groups=c.get('diagnostic_terms',[])
            matched=bool(groups) and all(any(term.casefold() in content for term in alternatives) for alternatives in groups)
            judgment={'correct':None,'explanation_correct':None,'faithfulness':None,'clarity':None,'abstained':None,'workflow_ok':None,
                'rationale':'Not semantically reviewed; lexical reference signal is diagnostic only: '+str(matched)}
        result={'id':r['id'],'difficulty':c.get('difficulty','demonstration'),'domain':c.get('domain','mathematics'),
            **judgment,'format_ok':format_ok(r['answer']),
            'latency_s':r['latency_s'],'model_calls':r['model_calls'],'operational_failure':bool(r['failure']),
            'answer_sha256':r['answer_sha256'],'semantic_review_complete':j is not None}
        result['composite']=(.4*result['correct']+.2*result['format_ok']+.2*result['faithfulness']/5+.2*result['clarity']/5) if j else None
        results.append(result)
    complete=all(r['semantic_review_complete'] for r in results)
    summary={'semantic_review_complete':complete,'status':'finalized hash-bound semantic review' if complete else 'PROVISIONAL: semantic review required; no semantic scores have been invented',
        'count':len(results),'operational_failures':sum(r['operational_failure'] for r in results),
        'format_compliance':statistics.mean(r['format_ok'] for r in results),
        'mean_latency_s':statistics.mean(r['latency_s'] for r in results),'p95_latency_s':sorted(r['latency_s'] for r in results)[math.ceil(.95*len(results))-1],
        'model_calls':sum(r['model_calls'] for r in results),'max_model_calls':max(r['model_calls'] for r in results),
        'accuracy_by_difficulty':{d:statistics.mean(r['correct'] for r in results if r['difficulty']==d) if complete else None for d in sorted({r['difficulty'] for r in results})},
        'mean_faithfulness':statistics.mean(r['faithfulness'] for r in results) if complete else None,
        'mean_clarity':statistics.mean(r['clarity'] for r in results) if complete else None,
        'accuracy':statistics.mean(r['correct'] for r in results) if complete else None,
        'mean_composite':statistics.mean(r['composite'] for r in results) if complete else None,
        'composite_sample_std':statistics.stdev(r['composite'] for r in results) if complete and len(results)>1 else None,
        'latency_sample_std_s':statistics.stdev(r['latency_s'] for r in results) if len(results)>1 else 0.,
        'explanation_accuracy':statistics.mean(r['explanation_correct'] for r in results) if complete else None,
        'false_abstention_rate':sum(r['abstained'] and cases[r['id']].get('answerable',True) for r in results)/max(1,sum(c.get('answerable',True) for c in cases.values())) if complete else None,
        'notice':'AI-assisted reviews must be disclosed. Format is application serialization, not raw model compliance. Small authored suite is not representative population accuracy. P95 is nearest rank.'}
    atomic_json(folder/'scored_results.json',{'summary':summary,'results':results})
    return results,summary

def charts(root,name,results,summary):
    import matplotlib.pyplot as plt
    folder=Path(root)/'outputs/assessment'/name;folder.mkdir(parents=True,exist_ok=True)
    # Operational measurements are always actual; semantic charts appear only after review.
    fig,ax=plt.subplots(figsize=(10,3.5));ax.bar([r['id'] for r in results],[r['latency_s'] for r in results],color='#117d91');ax.set_ylabel('Actual total latency (s)');ax.tick_params(axis='x',rotation=50);ax.set_title('Observed response latency');fig.tight_layout();fig.savefig(folder/'latency.png',dpi=160);plt.show();plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,3.5))
    if summary['semantic_review_complete']:
        data=summary['accuracy_by_difficulty'];ax.bar(list(data),list(data.values()),color='#117d91');ax.set_ylim(0,1);ax.set_ylabel('Reviewed accuracy');ax.set_title('Answer correctness by difficulty')
    else:
        ax.axis('off');ax.text(.5,.5,'Semantic accuracy chart withheld\nRun the hash-bound review cell after reviewing new answers.',ha='center',va='center',wrap=True);ax.set_title('No unreviewed accuracy claim')
    fig.tight_layout();fig.savefig(folder/'accuracy.png',dpi=160);plt.show();plt.close(fig)

def show_summary(results,summary):
    from IPython.display import display,Markdown
    display(Markdown('**'+summary['status']+'**'))
    print(json.dumps(summary,indent=2))
    from ..evaluation.reporting import table
    table(results,['id','difficulty','correct','explanation_correct','format_ok','faithfulness','clarity','composite','latency_s','model_calls','semantic_review_complete'])

def verify_overlap(root,cases,development):
    def normalize(s):return ' '.join(re.findall(r'[a-z0-9]+',s.casefold()))
    old={normalize(c['query']) for c in development}
    for path in ['data/processed/composed.jsonl','data/test/development.jsonl','data/test/heldout.jsonl']:
        if (Path(root)/path).exists():
            old.update(normalize(r.get('instruction',r.get('query',''))) for r in read_jsonl(Path(root)/path))
    overlap=[c['id'] for c in cases if normalize(c['query']) in old]
    require(not overlap,'Exact normalized overlap: '+str(overlap))
    return {'exact_normalized_overlap':overlap,'checked_cases':len(cases),'limitation':'Exact normalized comparison does not establish semantic independence or absence from unknown pretraining data.'}
