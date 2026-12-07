"""Owner-authorized epoch-boundary continuation; never rewrites original weights.

Scoring is explicitly deferred, not marked passed. A new integrity-verified
recovery checkpoint advances only completed epoch bookkeeping. Optimizer,
scheduler, RNG and adapter tensors are preserved from the verified checkpoint.
"""
from pathlib import Path
import copy,json,math,sys,datetime,os,shutil,tempfile,random
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.common import read_json,read_jsonl,atomic_json,digest,file_hash,require

def next_epoch_state(state,row_count,micro,accumulation,seed,entry):
    require(state['phase']=='epoch_review_pending' and state['epoch']==0,'Expected first completed epoch review boundary.')
    require(state['batch_position']==math.ceil(row_count/micro),'First epoch batches are incomplete.')
    require(state['global_step']==math.ceil(math.ceil(row_count/micro)/accumulation),'First epoch optimizer updates are incomplete.')
    require(state['samples_processed']==row_count,'First epoch sample count differs.')
    out=copy.deepcopy(state);out['history']=[entry];out['epoch']=1;out['batch_position']=0
    ids=list(range(row_count));random.Random(seed+1).shuffle(ids)
    batches=[ids[i:i+micro] for i in range(0,row_count,micro)]
    out['sampler']={'seed':seed+1,'epoch':1,'order_sha256':digest(batches)}
    out['phase']='training';out['best_validation_loss']=entry['validation_loss']
    out['plateau_epochs']=0;out['eligible']=False
    return out

def prepare(root):
    import torch,fcntl
    from src.training import checkpoints
    from src.training.authorization import full_training_authorization
    from src.training.engine import epoch_order
    root=Path(root);cfg=read_json(root/'configs/pilot_sampling_v2.json')
    consent=read_json(root/'configs/complete_two_epochs_authorization.json')
    require(consent.get('approved') is True and consent.get('user_instruction'),'Explicit two-epoch instruction missing.')
    require(consent['configuration_sha256']==digest(cfg),'Two-epoch configuration changed.')
    require(cfg['training']['epochs']==2,'This continuation is bounded to the established two-epoch schedule.')
    full_training_authorization(root,cfg)
    pointer=read_json(root/'outputs/runs/full_active.json');require(pointer['run']==consent['run'],'Unexpected active run.')
    run=root/pointer['run'];source=run/consent['checkpoint']
    require(file_hash(source/'manifest.json')==consent['checkpoint_manifest_sha256'],'Authorized checkpoint changed.')
    manifest=checkpoints.verify(source,pointer['identity'])
    loss=read_json(run/'evaluation_epoch_1/validation.json')
    require(loss['checkpoint']==source.name and loss['examples']==2770,'Epoch-one validation is not bound to the exact checkpoint/full validation set.')
    rows=read_jsonl(root/'data/train/encoded.jsonl');c=cfg['training']
    # The original source pointer and every checkpoint file are preserved.
    entry={'epoch':1,'checkpoint':source.name,'validation_loss':loss['assistant_token_nll'],
           'retention_passed':None,'useful_improvement':None,'semantic_review_status':'deferred_by_owner',
           'metrics_file':str((run/'evaluation_epoch_1/deferred_review.json').relative_to(root))}
    state=next_epoch_state(manifest['state'],len(rows),c['microbatch'],c['gradient_accumulation'],cfg['seed'],entry)
    require(state['sampler']['order_sha256']==digest(epoch_order(rows,cfg['seed'],1,c['microbatch'])),'Epoch-two sampler mismatch.')
    target=run/f"step_{state['global_step']:08d}_{digest(state)[:12]}"
    lockpath=root/'outputs/runtime/training.lock';lockpath.parent.mkdir(parents=True,exist_ok=True)
    with lockpath.open('a+') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        report_path=run/'continuation_to_epoch_two.json'
        if report_path.exists():
            report=read_json(report_path);latest=checkpoints.latest(run,pointer['identity']);require(latest is not None,'No valid recovery checkpoint.');checkpoints.verify(latest,pointer['identity'])
            return report
        require(read_json(run/'latest.json')['checkpoint']==source.name,'Active checkpoint advanced; do not recreate boundary.')
        recovery=torch.load(source/'recovery.pt',map_location='cpu',weights_only=False)
        require(recovery['state']==manifest['state'],'Recovery state differs from verified manifest.')
        recovery['state']=state
        temp=Path(tempfile.mkdtemp(dir=run,prefix='.epoch_transition_'))
        try:
            for name in manifest['files']:
                if name!='recovery.pt':shutil.copy2(source/name,temp/name)
            torch.save(recovery,temp/'recovery.pt')
            atomic_json(temp/'manifest.json',dict(manifest,state=state,files={f.name:file_hash(f) for f in temp.iterdir() if f.is_file()}))
            atomic_json(temp/'COMPLETE.json',{'manifest_sha256':file_hash(temp/'manifest.json'),'timestamp':datetime.datetime.now(datetime.timezone.utc).isoformat()})
            checkpoints.verify(temp,pointer['identity'])
            for name in manifest['files']:
                if name!='recovery.pt':require(file_hash(temp/name)==manifest['files'][name],'Immutable adapter/tokenizer changed.')
            os.replace(temp,target)
        except BaseException:
            raise  # Preserve incomplete evidence; never restore an incomplete folder.
        report={'authorization_sha256':file_hash(root/'configs/complete_two_epochs_authorization.json'),
                'source_checkpoint':source.name,'source_manifest_sha256':file_hash(source/'manifest.json'),
                'continuation_checkpoint':target.name,'adapter_sha256':file_hash(target/'adapter_model.safetensors'),
                'global_step':state['global_step'],'completed_optimizer_epochs':1,'next_epoch':2,
                'semantic_review':'deferred, not passed','optimizer_scheduler_rng_preserved':True,
                'policy':'Complete the already configured two epochs, then score exact newly generated answers. No evidence of improved accuracy is inferred.'}
        atomic_json(run/'status_before_epoch_two_continuation.json',read_json(run/'status.json'))
        atomic_json(run/'evaluation_epoch_1/deferred_review.json',{'status':'semantic_review_deferred','validation':loss,'gates':[],'retention_passed':None,'explanation_correctness':'not scored','user_authorization':report['authorization_sha256']})
        atomic_json(run/'epoch_1.json',entry);atomic_json(run/'best_validation.json',entry)
        atomic_json(run/'continuation_to_epoch_two.json',report)
        atomic_json(run/'latest.json',{'checkpoint':target.name,'global_step':state['global_step'],'timestamp':read_json(target/'COMPLETE.json')['timestamp']})
        atomic_json(run/'status.json',{'status':'epoch_two_authorized','completed_optimizer_epochs':1,'semantic_review':'deferred','next_action':'Resume unchanged training engine from the continuation checkpoint.'})
        return report

def main():
    report=prepare(ROOT);print('EPOCH_TWO_CONTINUATION',json.dumps(report),flush=True)
    if '--run' not in sys.argv:return
    from src.workflow import run_training
    cfg=read_json(ROOT/'configs/pilot_sampling_v2.json')
    result=run_training(ROOT,cfg,'full',False,'auto')
    atomic_json(ROOT/'outputs/runs/epoch_two_runner_result.json',result)
    print('EPOCH_TWO_RUNNER_RESULT',json.dumps(result),flush=True)
if __name__=='__main__':main()
