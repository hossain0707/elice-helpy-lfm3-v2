"""Atomic completed-step checkpoints; only trusted, integrity-checked local state."""
from pathlib import Path
import datetime,json,os,random,shutil,tempfile
from ..common import atomic_json,digest,file_hash,read_json,require

def identity(root,cfg,data_manifest):
    root=Path(root);sources={str(p.relative_to(root)):file_hash(p) for directory in ['src/training','src/data','src/evaluation'] for p in (root/directory).glob('*.py')}
    return {'configuration':digest(cfg),'dataset':digest(data_manifest),'base_revision':cfg['model']['revision'],'tokenizer_template':data_manifest['template_sha256'],'implementation':digest(sources)}

def verify(folder,expected=None):
    folder=Path(folder);require((folder/'COMPLETE.json').is_file(),'Incomplete checkpoint; completion marker missing.')
    marker=read_json(folder/'COMPLETE.json');manifest=read_json(folder/'manifest.json')
    require(marker['manifest_sha256']==file_hash(folder/'manifest.json'),'Checkpoint manifest corrupt.')
    if expected is not None:require(manifest['identity']==expected,'Checkpoint/model/data/config/code identity mismatch.')
    for name,h in manifest['files'].items():
        require(Path(name).name==name,'Checkpoint filenames must be plain files.')
        require((folder/name).is_file() and file_hash(folder/name)==h,'Corrupt checkpoint file: '+name)
    return manifest

def save(run,model,tokenizer,optimizer,scheduler,state,binding,scaler=None):
    import torch,numpy as np
    run=Path(run);run.mkdir(parents=True,exist_ok=True);step=state['global_step'];target=run/f'step_{step:08d}_{digest(state)[:12]}'
    if target.exists():
        old=verify(target,binding);require(old['state']==state,'Refuse to overwrite an existing step checkpoint with different state.');return target
    # Conservative disk reserve includes adapter + optimizer/RNG state and temporary writing.
    needed=max(512*2**20,sum(p.numel()*p.element_size() for p in model.parameters() if p.requires_grad)*12)
    require(shutil.disk_usage(run).free>needed*2,'Insufficient storage for an atomic recovery checkpoint.')
    temp=Path(tempfile.mkdtemp(dir=run,prefix='.incomplete_'))
    try:
        model.save_pretrained(temp,safe_serialization=True);tokenizer.save_pretrained(temp)
        recovery={'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict() if scaler else None,'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],'state':state}
        torch.save(recovery,temp/'recovery.pt')
        atomic_json(temp/'manifest.json',{'identity':binding,'state':state,'files':{p.name:file_hash(p) for p in temp.iterdir() if p.is_file()},'trusted_state_notice':'recovery.pt is pickle-bearing; load only your own locally generated hash-verified checkpoint.'})
        atomic_json(temp/'COMPLETE.json',{'manifest_sha256':file_hash(temp/'manifest.json'),'timestamp':datetime.datetime.now(datetime.timezone.utc).isoformat()})
        os.replace(temp,target)
        atomic_json(run/'latest.json',{'checkpoint':target.name,'global_step':step,'timestamp':read_json(target/'COMPLETE.json')['timestamp']})
    except BaseException:
        # Leave incomplete directory as evidence; it is never eligible for recovery.
        raise
    return target

def latest(run,binding):
    run=Path(run);valid=[];invalid=[]
    for p in run.glob('step_*'):
        try:m=verify(p,binding);valid.append((m['state']['global_step'],read_json(p/'COMPLETE.json')['timestamp'],p))
        except (RuntimeError,ValueError,FileNotFoundError,json.JSONDecodeError) as exc:invalid.append({'path':p.name,'reason':str(exc)})
    atomic_json(run/'recovery_scan.json',{'invalid_or_incompatible':invalid,'valid_count':len(valid)})
    return max(valid,key=lambda x:(x[0],x[1]))[2] if valid else None

def restore(folder,model,optimizer,scheduler,binding,scaler=None):
    import torch,numpy as np
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict
    manifest=verify(folder,binding);folder=Path(folder)
    result=set_peft_model_state_dict(model,load_file(str(folder/'adapter_model.safetensors')))
    require(not result.unexpected_keys,'Unexpected adapter keys on restore.')
    # Deliberately not accepting arbitrary internet recovery.pt files.
    data=torch.load(folder/'recovery.pt',map_location='cpu',weights_only=False)
    optimizer.load_state_dict(data['optimizer']);scheduler.load_state_dict(data['scheduler'])
    if scaler and data['scaler']:scaler.load_state_dict(data['scaler'])
    random.setstate(data['python_rng']);np.random.set_state(data['numpy_rng']);torch.set_rng_state(data['torch_rng'])
    if torch.cuda.is_available():torch.cuda.set_rng_state_all(data['cuda_rng'])
    require(data['state']==manifest['state'],'Recovery state/manifest disagree.')
    return data['state']

def prune_recovery(run,keep):
    run=Path(run);protected=set()
    for p in run.glob('epoch_*.json'):protected.add(read_json(p)['checkpoint'])
    for name in ['best_validation.json','best_retention.json','best_format.json','selected.json','latest.json']:
        p=run/name
        if p.exists():protected.add(read_json(p)['checkpoint'])
    steps=sorted(run.glob('step_*'),reverse=True)
    for p in steps[keep:]:
        if p.name not in protected:
            verify(p);require(p.resolve().parent==run.resolve(),'Unsafe recovery cleanup path.');shutil.rmtree(p)
