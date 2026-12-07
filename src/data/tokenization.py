"""Complete native serialization; explicit assistant spans; no target truncation."""
from pathlib import Path
from collections import Counter,defaultdict
import math,random,re
from ..common import atomic_json,check_receipt,digest,file_hash,read_json,read_jsonl,receipt,require,save_jsonl
from ..training.model import load_tokenizer

EDUCATIONAL_SYSTEM='You are Helpy, an educational assistant. Give a mathematically and factually sound educational explanation in <reasoning> tags, followed by the final answer in <response> tags. Preserve necessary qualifications and units.'

def to_helpy(instruction: str, reasoning: str, response: str) -> str:
    return f'Instruction: {instruction}\n<reasoning>\n{reasoning}\n</reasoning>\n<response>\n{response}\n</response>'

def target(reasoning,response):return f'<reasoning>\n{reasoning}\n</reasoning>\n<response>\n{response}\n</response>'

def messages_for(row,cfg):
    if 'messages' in row:return row['messages']
    mode=cfg['tokenization']['educational_thinking']
    require(mode in ['helpy_only','native_and_helpy'],'Select educational_thinking after inspecting native behavior; no implicit reasoning suppression.')
    thinking=row['reasoning'] if mode=='native_and_helpy' else ''
    require(all(tag not in row['reasoning']+row['response'] for tag in ['<reasoning>','</reasoning>','<response>','</response>']),'Source contains nested Helpy tags; review instead of generating a malformed target.')
    return [{'role':'system','content':EDUCATIONAL_SYSTEM},{'role':'user','content':row['instruction']},{'role':'assistant','reasoning_content':thinking,'content':target(row['reasoning'],row['response'])}]

def serialize(tok,messages,cfg,generation=False):
    return tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=generation,enable_thinking=cfg['tokenization']['enable_thinking'],preserve_thinking=cfg['tokenization']['preserve_thinking'])

def encode_row(row,tok,cfg):
    messages=messages_for(row,cfg);text=serialize(tok,messages,cfg);ids=tok(text,add_special_tokens=False)['input_ids'];labels=[-100]*len(ids);spans=[]
    for i,message in enumerate(messages):
        if message['role']!='assistant':continue
        require(i>0,'Assistant without preceding context.')
        prompt=serialize(tok,messages[:i],cfg,True);partial=serialize(tok,messages[:i+1],cfg)
        prefix=tok(prompt,add_special_tokens=False)['input_ids'];end=tok(partial,add_special_tokens=False)['input_ids']
        require(ids[:len(end)]==end and end[:len(prefix)]==prefix,'Native token boundary mismatch; inspect template/special tokens before training.')
        require(len(end)>len(prefix),'Empty supervised assistant span.')
        eos=[j for j,t in enumerate(end) if t==tok.eos_token_id and j>=len(prefix)]
        require(eos,'Native assistant turn must contain its EOS.')
        stop=eos[-1]+1
        require(not tok.decode(end[stop:],skip_special_tokens=False).strip(),'Non-whitespace content follows the assistant EOS.')
        start=len(prefix)
        if row['kind']=='replay' and not message.get('reasoning_content') and cfg['tokenization']['enable_thinking']:
            # Response-only sources provide no original native thought trace.
            # Do not teach the model to terminate thinking immediately merely
            # because these independently validated references omit that trace.
            closing=tok.encode('</think>',add_special_tokens=False)
            require(end[start:start+len(closing)]==closing,'Unexpected empty-thinking replay boundary; inspect native template.')
            start+=len(closing)
        labels[start:stop]=ids[start:stop];spans.append([start,stop])
    require(spans and any(x!=-100 for x in labels),'No supervised assistant tokens.')
    if row['kind']!='replay':
        require(row['reasoning'] in text and row['response'] in text,'Native template altered essential educational content.')
        require(text.count('<reasoning>')>=1 and text.count('</response>')>=1,'Required target structure lost.')
    require(tok.decode(ids,skip_special_tokens=False)==text,'Tokenizer round trip changed serialization; manual review required.')
    return {'id':row['id'],'record_hash':row['record_hash'],'group':row['group'],'category':row['category'],'kind':row['kind'],'input_ids':ids,'labels':labels,'assistant_spans':spans,'length':len(ids)}

class Collator:
    def __init__(self,pad_id):self.pad_id=pad_id
    def __call__(self,rows):
        import torch
        n=max(len(r['input_ids']) for r in rows);ids=[];labels=[];masks=[]
        for row in rows:
            k=n-len(row['input_ids']);ids.append(row['input_ids']+[self.pad_id]*k);labels.append(row['labels']+[-100]*k);masks.append([1]*len(row['input_ids'])+[0]*k)
        return {'input_ids':torch.tensor(ids),'labels':torch.tensor(labels),'attention_mask':torch.tensor(masks),'is_replay':torch.tensor([r['kind']=='replay' for r in rows],dtype=torch.bool)}

def tokenize_split(root,cfg):
    check_receipt(root,'composition');tok=load_tokenizer(root,cfg);rows=read_jsonl(Path(root)/'data/processed/composed.jsonl');encoded=[];over=[]
    binding=digest({'implementation_sha256':file_hash(Path(__file__)),'composition':file_hash(Path(root)/'data/processed/composed.jsonl'),'tokenization':cfg['tokenization'],'model':cfg['model'],'seed':cfg['seed'],'max_length':cfg['max_length'],'template':__import__('hashlib').sha256(tok.chat_template.encode()).hexdigest()});cached=Path(root)/'outputs/stages/tokenization.json'
    if cached.exists() and read_json(cached).get('binding')==binding:return check_receipt(root,'tokenization',binding)
    for row in rows:
        item=encode_row(row,tok,cfg)
        if item['length']>cfg['max_length']:over.append({'id':row['id'],'length':item['length'],'category':row['category'],'record_hash':row['record_hash'],'treatment':'excluded without truncation'})
        else:encoded.append(item)
    groups=defaultdict(list)
    for row in encoded:groups[row['group']].append(row)
    keys=sorted(groups);random.Random(cfg['seed']).shuffle(keys);count=math.ceil(len(encoded)*.2);train=[];validation=[]
    for key in keys:
        group=groups[key];dest=validation if len(validation)+len(group)<=count else train;dest.extend(group)
    require(len(validation)==count,'Group constraints cannot produce exact requested split; review group allocation without breaking groups.')
    require(len(train)>=1000,'Insufficient training examples after complete-target filtering.')
    require(any(x['kind']=='replay' for x in train),'No replay survived length/group filtering.')
    require(not ({x['group'] for x in train}&{x['group'] for x in validation}),'Cross-split grouped overlap.')
    trainpath=Path(root)/'data/train/encoded.jsonl';valpath=Path(root)/'data/validation/encoded.jsonl'
    th=save_jsonl(trainpath,train);vh=save_jsonl(valpath,validation);atomic_json(Path(root)/'reports/overlength.json',over)
    manifest={'seed':cfg['seed'],'max_length':cfg['max_length'],'train':len(train),'validation':len(validation),'retained':len(encoded),'overlength_excluded':len(over),'train_sha256':th,'validation_sha256':vh,'template_sha256':__import__('hashlib').sha256(tok.chat_template.encode()).hexdigest(),'model_revision':cfg['model']['revision'],'tokenization_config':cfg['tokenization'],'tokenization_sha256':digest(cfg['tokenization']),'tokenization_code_sha256':file_hash(Path(__file__)),'response_only_replay_policy':'mask immediate native closing-think token; supervise supplied final response and EOS without inventing native thoughts','composed_sha256':file_hash(Path(root)/'data/processed/composed.jsonl'),'quality_report_sha256':file_hash(Path(root)/'reports/quality_report.json'),'training_by_category':dict(Counter(x['category'] for x in train)),'training_by_kind':dict(Counter(x['kind'] for x in train)),'evaluation_files':read_json(Path(root)/'reports/quality_report.json')['eval_files'],'frozen':False}
    atomic_json(Path(root)/'data/processed/dataset_manifest.json',manifest)
    samples=[];lookup={r['id']:r for r in rows}
    for row in random.Random(cfg['seed']).sample(encoded,min(3,len(encoded))):samples.append({'id':row['id'],'original':lookup[row['id']],'decoded':tok.decode(row['input_ids'],skip_special_tokens=False),'supervised_spans':[tok.decode(row['input_ids'][a:b],skip_special_tokens=False) for a,b in row['assistant_spans']],'length':row['length']})
    atomic_json(Path(root)/'reports/tokenization_audit.json',{'samples':samples,'review_required':'Inspect complete reasoning, native thinking controls, boundaries, padding and EOS. native_and_helpy duplicates educational explanation; helpy_only serializes empty native thinking for adaptation only; neither is automatically proven capability-preserving.'})
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(16,4),constrained_layout=True)
    axes[0].hist([[r['length'] for r in train],[r['length'] for r in validation]],bins=30,label=['train','validation']);axes[0].axvline(512,color='red',linestyle='--');axes[0].legend();axes[0].set(title='Complete serialized lengths',xlabel='Tokens',ylabel='Examples')
    c=manifest['training_by_category'];axes[1].bar(c.keys(),c.values());axes[1].tick_params(axis='x',rotation=30);axes[1].set(title='Actual retained training composition',ylabel='Examples')
    sources=Counter()
    for row in train:sources[row['id'].split(':',1)[0]]+=1
    axes[2].barh(list(sources),list(sources.values()));axes[2].set(title='Actual training source distribution',xlabel='Examples')
    out=Path(root)/'outputs/charts/data_quality.png';out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(out,dpi=140)
    return receipt(root,'tokenization','passed',{'train':len(train),'validation':len(validation),'frozen':False,'next_action':'Review tokenization_audit and approve the exact manifest before freezing.'},binding=binding,artifacts=[trainpath,valpath,Path(root)/'data/processed/dataset_manifest.json',Path(root)/'reports/tokenization_audit.json'])

def freeze(root,cfg):
    check_receipt(root,'tokenization');check_receipt(root,'protocol_freeze');path=Path(root)/'data/processed/dataset_manifest.json';manifest=read_json(path);approval=read_json(Path(root)/'configs/dataset_freeze_approval.json')
    require(approval.get('reviewer') and approval.get('approved') is True and approval.get('manifest_sha256')==file_hash(path),'Dataset freeze approval missing/stale.')
    for name,h in manifest['evaluation_files'].items():require(file_hash(Path(root)/name)==h,'Evaluation inputs changed since leakage exclusion; revalidate affected data before freezing.')
    if not 20000<=manifest['train']<=30000:require(approval.get('count_deviation_justification'),'Document any departure from the 20kâ€“30k actual training target.')
    frozen=dict(manifest,frozen=True,freeze_approval=approval);dest=Path(root)/'data/processed/frozen_manifest.json'
    if dest.exists():require(read_json(dest)==frozen,'Frozen dataset already differs; create a distinct dataset version before retraining.')
    else:atomic_json(dest,frozen)
    return receipt(root,'dataset_freeze','passed',{'train':manifest['train'],'validation':manifest['validation']},binding=digest(frozen),artifacts=[dest,Path(root)/'data/train/encoded.jsonl',Path(root)/'data/validation/encoded.jsonl'])
