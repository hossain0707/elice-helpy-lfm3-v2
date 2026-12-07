"""Device-aware copy of the established V2 generation methodology. Original training source is unchanged."""
from pathlib import Path
import contextlib,hashlib,math,random,re,time
from ..common import atomic_json,digest,file_hash,read_json,read_jsonl,require
from ..data.tokenization import EDUCATIONAL_SYSTEM,serialize,Collator

def response_content(text):
    # Parse only native wire-level thinking delimiters; never add Helpy tags or fix text.
    return text.split('</think>',1)[1].strip() if '</think>' in text else text.strip()

def format_ok(content):
    return bool(re.fullmatch(r'\s*<reasoning>\s*\S[\s\S]*?</reasoning>\s*<response>\s*\S[\s\S]*?</response>\s*',content)) and all(content.count(tag)==1 for tag in ['<reasoning>','</reasoning>','<response>','</response>'])

def preserve_rng(function):
    def wrapped(*args,**kwargs):
        import numpy as np,torch
        states=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
        try:return function(*args,**kwargs)
        finally:
            random.setstate(states[0]);np.random.set_state(states[1]);torch.set_rng_state(states[2]);torch.cuda.set_rng_state_all(states[3])
    return wrapped

@preserve_rng
def run_cases(root,cfg,model,tok,cases,condition,label,output_dir,model_identity):
    import torch
    from ..monitoring.resources import resources
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True);path=output_dir/f'{label}_{condition}.jsonl'
    identity=digest({'model':model_identity,'generation':cfg['generation'],'tokenization':cfg['tokenization'],'cases':cases,'condition':condition})
    records=read_jsonl(path) if path.exists() else [];require(all(r['identity']==identity for r in records),'Existing generation records are incompatible; use a separate output label.')
    require(len({r['id'] for r in records})==len(records),'Duplicate generation records.');done={r['id'] for r in records};require(done<={c['id'] for c in cases},'Existing case IDs differ.')
    model.eval()
    for case in cases:
        if case['id'] in done:continue
        seed=int(hashlib.sha256((str(cfg['seed'])+case['id']).encode()).hexdigest()[:8],16);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        messages=([{'role':'system','content':EDUCATIONAL_SYSTEM}] if condition=='helpy' else [])+[{'role':'user','content':case['query']}]
        prompt=serialize(tok,messages,cfg,True);batch=tok(prompt,return_tensors='pt',add_special_tokens=False)
        n=batch['input_ids'].shape[-1]
        record={'id':case['id'],'category':case['category'],'critical':case.get('critical',False),'query':case['query'],'reference':case['reference'],'expected_final_answer':case.get('expected_final_answer',case['reference']),'expected_explanation':case.get('reference_explanation'),'scoring_notes':case['scoring_notes'],'condition':condition,'label':label,'identity':identity,'input_tokens':n,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest()}
        device=model.get_input_embeddings().weight.device
        start=time.perf_counter()
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
        try:
            require(n<=cfg['generation']['max_input_tokens'],'Evaluation input exceeds configured limit; no silent truncation.')
            inputs={k:v.to(device) for k,v in batch.items()}
            if device.type=='cuda':torch.cuda.synchronize()
            start=time.perf_counter()
            generation={k:v for k,v in cfg['generation'].items() if k!='max_input_tokens'}
            with torch.inference_mode():out=model.generate(**inputs,**generation,use_cache=True,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
            if device.type=='cuda':torch.cuda.synchronize()
            tokens=out[0,n:].tolist();new=tok.decode(tokens,skip_special_tokens=False)
            prefix='<think>' if cfg['tokenization']['enable_thinking'] else '<think></think>'
            native=prefix+new;native=native.replace(tok.eos_token,'') if tok.eos_token else native;content=response_content(native)
            record.update(raw_generated_text=new,native_assistant_transcript=prefix+new,content=content,answer_sha256=hashlib.sha256(content.encode()).hexdigest(),raw_generation_sha256=hashlib.sha256(new.encode()).hexdigest(),generated_token_ids=tokens,generated_tokens=len(tokens),termination_reason='eos' if tok.eos_token_id in tokens else 'generation_limit',raw_helpy_format_ok=format_ok(content),operational_failure=False)
            del out,inputs
        except (RuntimeError,ValueError) as exc:
            record.update(content='',answer_sha256=hashlib.sha256(b'').hexdigest(),generated_tokens=0,termination_reason='exception',operational_failure=True,error_type=type(exc).__name__,error=str(exc),raw_helpy_format_ok=False)
            if isinstance(exc,torch.cuda.OutOfMemoryError):torch.cuda.empty_cache()
        record.update(latency_s=time.perf_counter()-start,resources=resources(torch,root))
        from ..evaluation.deterministic import suggest
        record['deterministic_verification']=suggest(case,record['content'],cfg)
        with path.open('a',encoding='utf-8') as f:
            f.write(__import__('json').dumps(record,ensure_ascii=False,allow_nan=False)+'\n');f.flush();__import__('os').fsync(f.fileno())
        records.append(record)
    packet={'identity':identity,'records_file':str(path.relative_to(root)),'records_sha256':file_hash(path),'judgments':[{'id':r['id'],'answer_sha256':r['answer_sha256'],'raw_generation_sha256':r.get('raw_generation_sha256'),'record_sha256':digest(r),'correct':None,'explanation_correct':None,'instruction_following':None,'faithfulness':None,'clarity':None,'reviewer':None,'method':None,'rationale':None} for r in records],'notice':'Populate a separate reviews JSON; read full native stream, content and scoring notes. No previous judgments or automated semantic claims are imported.'}
    atomic_json(path.with_suffix('.review_packet.json'),packet)
    return records

def validation_loss(model,rows,collator):
    import torch
    total=0.;count=0;model.eval();start=time.perf_counter()
    with torch.inference_mode():
        for row in rows:
            batch=collator([row]);batch.pop('is_replay');batch={k:v.to(model.get_input_embeddings().weight.device) for k,v in batch.items()}
            n=batch['labels'][:,1:].ne(-100).sum().item();loss=model(**batch,use_cache=False).loss
            require(torch.isfinite(loss).item(),'Nonfinite validation loss.');total+=loss.item()*n;count+=n
    require(count>0,'Empty validation targets.');mean=total/count
    return {'assistant_token_nll':mean,'perplexity':math.exp(mean) if mean<700 else None,'supervised_tokens':count,'examples':len(rows),'elapsed_s':time.perf_counter()-start}

def validation_cases(root,cfg):
    rows=read_jsonl(Path(root)/'data/validation/encoded.jsonl');lookup={r['id']:r for r in read_jsonl(Path(root)/'data/processed/composed.jsonl')}
    selected=[lookup[r['id']] for r in rows if lookup[r['id']]['kind']!='replay'];random.Random(cfg['seed']).shuffle(selected)
    from ..data.tokenization import target
    return [{'id':'VAL:'+r['id'],'query':r['instruction'],'reference':target(r['reasoning'],r['response']),'expected_final_answer':r['response'],'reference_explanation':r['reasoning'],'category':r['category'],'scoring_notes':'Final answer, units and explanation correctness scored separately; source reference may need justified ambiguity review. Validation ROUGE-L uses the complete reference Helpy target.'} for r in selected[:cfg['evaluation']['validation_generation_examples']]]
