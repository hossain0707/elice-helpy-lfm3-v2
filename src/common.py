"""Portable paths, integrity, prerequisites and immutable stage receipts."""
from pathlib import Path
import datetime, hashlib, json, math,os, tempfile

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def read_jsonl(path):return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').split('\n') if s.strip()]

def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,temp=tempfile.mkstemp(dir=path.parent,prefix='.'+path.name,suffix='.tmp')
    try:
        with os.fdopen(fd,'w',encoding='utf-8',newline='\n') as f:
            json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
        os.replace(temp,path)
    finally:
        if Path(temp).exists():Path(temp).unlink()

def save_jsonl(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='\n') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n')
    return file_hash(path)

def inside(root,path):
    root=Path(root).resolve();path=Path(path);path=(root/path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_relative_to(root):raise ValueError('Path must remain inside V2: '+str(path))
    return path

def require(condition,message):
    if not condition:raise RuntimeError(message)

def check_receipt(root,stage,binding=None):
    p=Path(root)/'outputs/stages'/f'{stage}.json'
    require(p.is_file(),f'Missing prerequisite {stage}; run its enabled notebook section first.')
    result=read_json(p);require(result['status']=='passed',f'Prerequisite {stage} has not passed.')
    if binding is not None:require(result.get('binding')==binding,f'{stage} is stale for the current inputs.')
    for name,h in result.get('artifacts',{}).items():
        path=inside(root,name);require(path.is_file() and file_hash(path)==h,'Changed/missing prerequisite artifact: '+name)
    return result

def receipt(root,stage,status,details,binding=None,artifacts=()):
    root=Path(root);record={'stage':stage,'status':status,'observed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'binding':binding,'details':details,'artifacts':{str(Path(p).resolve().relative_to(root.resolve())).replace('\\','/'):file_hash(p) for p in artifacts}}
    atomic_json(root/'outputs/stages'/f'{stage}.json',record)
    statepath=root/'progress.json';state=read_json(statepath) if statepath.exists() else {}
    state.update(current_phase=stage,next_permitted_action=details.get('next_action','Review stage output'),latest_stage_status=status)
    state.setdefault('stages',{})[stage]={'status':status,'binding':binding,'observed_utc':record['observed_utc']}
    atomic_json(statepath,state);return record

def configure_cache(root):
    root=Path(root).resolve()
    # Set before importing HF libraries; reject caches inherited from another project.
    for name,folder in {'HF_HOME':'models/cache/huggingface','HF_DATASETS_CACHE':'data/cache','TORCH_HOME':'models/cache/torch','TRITON_CACHE_DIR':'models/cache/triton','PIP_CACHE_DIR':'outputs/cache/pip'}.items():
        path=inside(root,folder);path.mkdir(parents=True,exist_ok=True);os.environ[name]=str(path)
    os.environ['TOKENIZERS_PARALLELISM']='false'

def load_config(root):
    config=read_json(Path(root)/'configs/fine_tuning.json')
    require(config['max_length']==512,'Assessed sequence limit must remain 512.')
    require(config['model']['id']=='LiquidAI/LFM3-1.7B','Start from the specified original public checkpoint, never a previous adapter or an unapproved replacement.')
    require(2<=config['training']['epochs']<=5,'Assessed epoch budget must be between 2 and 5.')
    require(config['seed']==42,'Assessed split seed must remain 42.')
    require(config['pilot']['principal_configurations'] in [1,2],'Bound pilot search to one or two configurations.')
    require(config['training']['microbatch']>0 and config['training']['gradient_accumulation']>0,'Batch sizes must be positive.')
    require(config['loss']['replay_weight']>0 and config['loss']['kl_weight']>=0 and config['loss']['temperature']>0,'Invalid retention objective weights/temperature.')
    require(all(math.isfinite(config['loss'][k]) for k in ['replay_weight','kl_weight','temperature']),'Nonfinite loss configuration.')
    require(config['tokenization']['padding']=='right' and config['tokenization']['preserve_thinking'] is True,'Prepared assistant-span implementation requires right padding and preserved prior assistant thinking.')
    require(config['resources']['precision']=='bf16','Prepared model path is CUDA/BF16; do not silently enable untested precision.')
    return config
