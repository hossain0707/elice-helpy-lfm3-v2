"""Single-GPU completed-step training with exact input position and gated epochs.

Manual semantic review pauses are intentional. They cannot be replaced by a loss
threshold. No final-test cases are consulted here.
"""
from pathlib import Path
import copy,datetime,gc,json,math,random,time
from ..common import atomic_json,check_receipt,configure_cache,digest,file_hash,inside,read_json,read_jsonl,require
from . import checkpoints
from .pilot_design import suffix, mode_name, proportional_subset
from .model import load_base,load_tokenizer,fresh_adapter
from .objective import retention_loss
from ..data.tokenization import Collator
from ..evaluation.generation import run_cases,validation_loss
from ..evaluation.protocol import verify_protocol
from ..evaluation.scoring import reviewed,paired_gate
from ..monitoring.dashboard import Dashboard
from ..monitoring.resources import assert_training_hardware,resources

def seed_all(seed):
    import numpy as np,torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)

def release(model=None):
    import torch
    if model is not None:del model
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()

def to_device(batch):return {k:v.to('cuda') for k,v in batch.items()}

def build_optimizer(model,cfg,planned):
    import torch
    from transformers import get_cosine_schedule_with_warmup
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['lora']['learning_rate'],weight_decay=cfg['training']['weight_decay'])
    scheduler=get_cosine_schedule_with_warmup(opt,num_warmup_steps=math.ceil(planned*cfg['training']['warmup_ratio']),num_training_steps=planned)
    return opt,scheduler

def epoch_order(rows,seed,epoch,batch_size):
    ids=list(range(len(rows)));random.Random(seed+epoch).shuffle(ids)
    return [ids[i:i+batch_size] for i in range(0,len(ids),batch_size)]

def review_epoch(root,cfg,model,tok,run,state,checkpoint,validation,collator,binding):
    epoch=state['epoch'];folder=run/f'evaluation_epoch_{epoch+1}';folder.mkdir(parents=True,exist_ok=True)
    loss_path=folder/'validation.json'
    if loss_path.exists():loss=read_json(loss_path);require(loss['checkpoint']==checkpoint.name,'Stale validation binding.')
    else:
        loss=dict(validation_loss(model,validation,collator),checkpoint=checkpoint.name);atomic_json(loss_path,loss)
    cases=read_jsonl(Path(root)/cfg['evaluation']['development_suite']);protocol=verify_protocol(root,cfg)['protocol'];gates=[]
    for condition in ['native','helpy']:
        records=run_cases(root,cfg,model,tok,cases,condition,'candidate',folder,{'checkpoint_weights':file_hash(checkpoint/'adapter_model.safetensors'),'base_revision':cfg['model']['revision']})
        review_path=folder/f'candidate_{condition}.reviews.json'
        if not review_path.exists():return {'status':'awaiting_semantic_review','validation':loss,'next_action':'Complete '+str(review_path.relative_to(root))+' using the corresponding review_packet; then rerun this same training cell to resume without repeating optimizer steps.'}
        candidate=reviewed(records,review_path)
        basepath=Path(root)/'outputs/generations/baseline'/f'baseline_{condition}.jsonl'
        baseline=reviewed(read_jsonl(basepath),basepath.with_suffix('.reviews.json'))
        baseline=[r for r in baseline if r['id'] in {c['id'] for c in cases}]
        gates.append(paired_gate(baseline,candidate,protocol,condition))
    useful=any(g['useful_improvement'] for g in gates)
    validation_evidence=None
    if binding.get('mode','').startswith('pilot_'):
        baseline_loss=read_json(Path(root)/'outputs/generations/baseline/pilot_validation_loss.json')
        require(baseline_loss['examples']==loss['examples'],'Pilot and baseline validation subsets differ.')
        if cfg['pilot'].get('study_id'):
            proof=read_json(Path(root)/'reports/baseline_review_verification.json')['pilot_validation_identity']
            require(proof['ids_sha256']==digest([r['id'] for r in validation]) and proof['validation_file_sha256']==file_hash(Path(root)/'data/validation/encoded.jsonl') and proof['loss_file_sha256']==file_hash(Path(root)/'outputs/generations/baseline/pilot_validation_loss.json'),'Matched pilot validation identity changed.')
        relative=(baseline_loss['assistant_token_nll']-loss['assistant_token_nll'])/baseline_loss['assistant_token_nll']
        validation_evidence={'baseline_nll':baseline_loss['assistant_token_nll'],'candidate_nll':loss['assistant_token_nll'],'matched_examples':loss['examples'],'relative_improvement':relative,'predeclared_threshold':protocol['useful_validation_relative_improvement'],'not_mathematical_accuracy_evidence':True}
        useful=useful or relative>=protocol['useful_validation_relative_improvement']
    result={'status':'reviewed','epoch':epoch+1,'validation':loss,'gates':gates,'retention_passed':all(g['passed'] for g in gates),'useful_improvement':useful,'useful_validation_evidence':validation_evidence,'checkpoint':checkpoint.name,'identity':binding}
    atomic_json(folder/'reviewed_metrics.json',result);return result

def _train(root,cfg,mode,start_new=False,resume='auto'):
    import torch
    root=Path(root);assert_training_hardware(cfg,root);check_receipt(root,'dataset_freeze');check_receipt(root,'baseline_review');verify_protocol(root,cfg)
    if mode=='full':
        from .authorization import full_training_authorization
        full_training_authorization(root,cfg)
    else:check_receipt(root,'smoke'+suffix(cfg),digest({'configuration':cfg,'frozen_manifest':file_hash(root/'data/processed/frozen_manifest.json')}))
    require(mode in ['pilot_replay','pilot_kl','full'],'Unknown training mode.')
    local=copy.deepcopy(cfg)
    if mode=='pilot_replay':local['loss']['kl_weight']=0.
    if mode=='pilot_kl':require(local['loss']['kl_weight']>0,'KL pilot requires a positive predeclared KL weight.')
    manifest=read_json(root/'data/processed/frozen_manifest.json');check_receipt(root,'dataset_freeze',digest(manifest))
    require(manifest['tokenization_sha256']==digest(cfg['tokenization']) and manifest['model_revision']==cfg['model']['revision'],'Frozen data does not match the current tokenizer/model configuration.')
    rows=read_jsonl(root/'data/train/encoded.jsonl');validation=read_jsonl(root/'data/validation/encoded.jsonl')
    if mode!='full':
        if cfg['pilot'].get('sampling')=='proportional_category_kind':
            rows=proportional_subset(rows,cfg['pilot']['training_examples'],cfg['seed'],cfg['pilot']['minimum_per_bucket'])
        else:
            # Deterministic representative per-kind/category subset, not only first rows.
            buckets={}
            for row in rows:buckets.setdefault((row['category'],row['kind']),[]).append(row)
            subset=[];rng=random.Random(cfg['seed'])
            for key,bucket in sorted(buckets.items()):rng.shuffle(bucket);subset.extend(bucket[:max(1,cfg['pilot']['training_examples']//len(buckets))])
            rows=subset
        validation=validation[:cfg['pilot']['validation_examples']]
    binding=checkpoints.identity(root,local,manifest);binding['mode']=mode;binding['actual_train_ids']=digest([r['id'] for r in rows])
    epoch_budget=local['training']['epochs'] if mode=='full' else 1
    accumulation=cfg['training']['gradient_accumulation'];micro=cfg['training']['microbatch'];per_epoch=math.ceil(math.ceil(len(rows)/micro)/accumulation);planned=per_epoch*epoch_budget
    if mode!='full':require(planned<=cfg['pilot']['maximum_optimizer_updates'],'Pilot subset/batch settings exceed the frozen pilot budget.')
    run_label=mode_name(mode,cfg)
    pointer=root/'outputs/runs'/f'{run_label}_active.json';run=None;found=None
    if pointer.exists():
        record=read_json(pointer);run=root/record['run'];require(record['identity']==binding,'Active run differs. Do not silently restart or mix configurations; archive this run and choose a new study identifier explicitly.')
        found=checkpoints.latest(run,binding) if resume=='auto' else inside(root,resume)
        require(found is not None,'Existing run has no valid complete checkpoint. Inspect recovery_scan; explicit new-run authorization and a new run ID are required.')
    else:
        require(resume=='auto','Explicit resume path requires an existing compatible active-run pointer; never silently start a fresh run instead.')
        require(start_new,'No active run. Set START_NEW_RUN=True explicitly for this mode; auto-resume must never silently start from zero.')
        stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');parent='checkpoints' if mode=='full' else 'pilots';run=root/'models'/parent/(run_label+'_'+stamp);run.mkdir(parents=True,exist_ok=False)
        atomic_json(run/'config.json',local);atomic_json(run/'dataset_manifest.json',manifest);atomic_json(pointer,{'run':str(run.relative_to(root)),'identity':binding})
    seed_all(cfg['seed']);model=None
    try:
        model=load_base(root,local);tok=load_tokenizer(root,local);model=fresh_adapter(model,local,root);collator=Collator(tok.pad_token_id);optimizer,scheduler=build_optimizer(model,local,planned)
        state={'global_step':0,'epoch':0,'batch_position':0,'sampler':{'seed':cfg['seed'],'epoch':0,'order_sha256':digest(epoch_order(rows,cfg['seed'],0,micro))},'phase':'training','samples_processed':0,'tokens_processed':0,'elapsed_s':0.,'history':[],'best_validation_loss':None,'plateau_epochs':0,'eligible':False}
        resumed=found is not None
        if found:state=checkpoints.restore(found,model,optimizer,scheduler,binding)
        else:found=checkpoints.save(run,model,tok,optimizer,scheduler,state,binding)
        if state['phase'] in ['complete','rejected']:
            return {'run':str(run.relative_to(root)),'state':state,'status':'already_'+state['phase']}
        if state['phase']=='awaiting_continuation':
            consent=root/'configs'/f'continue_{run.name}_epoch_{state["epoch"]+1}.json'
            require(consent.exists(),'Further epochs require the evidence-bound continuation approval: '+str(consent.relative_to(root)))
            approval=read_json(consent);require(approval.get('approved') is True and approval.get('reviewer') and approval.get('metrics_sha256')==file_hash(run/f'evaluation_epoch_{state["epoch"]}/reviewed_metrics.json'),'Continuation approval missing/stale.');state['phase']='training'
        dashboard=Dashboard(root,run.name,torch);started=time.perf_counter();prior_elapsed=state['elapsed_s'];torch.cuda.reset_peak_memory_stats();latest_checkpoint=found
        while state['epoch']<epoch_budget:
            batches=epoch_order(rows,cfg['seed'],state['epoch'],micro)
            require(state['sampler']['order_sha256']==digest(batches),'Sampler/data order mismatch.')
            require(state['batch_position']%accumulation==0 or state['batch_position']==len(batches),'Checkpoint is not at an optimizer-step boundary.')
            if state['phase']=='training':
                model.train()
                for start in range(state['batch_position'],len(batches),accumulation):
                    group=batches[start:start+accumulation];optimizer.zero_grad(set_to_none=True)
                    # Capture pre-update RNG so an interrupted partial accumulation can
                    # be discarded and resumed from the last committed optimizer step.
                    import numpy as np
                    rng=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all());parts=[];samples=0;tokens=0
                    try:
                        for indices in group:
                            batch=to_device(collator([rows[j] for j in indices]));tokens+=batch['attention_mask'].sum().item();samples+=len(indices)
                            loss,metrics=retention_loss(model,batch,local);require(torch.isfinite(loss).item(),'Nonfinite training loss.')
                            (loss/len(group)).backward();parts.append(metrics);del loss,batch
                        gradients=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
                        require(gradients and all(torch.isfinite(g).all().item() for g in gradients),'Missing/nonfinite adapter gradients.')
                        norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],cfg['training']['gradient_clip']);require(torch.isfinite(norm).item(),'Nonfinite gradient norm.')
                        optimizer_transition=True
                        optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True)
                    except BaseException:
                        optimizer.zero_grad(set_to_none=True);random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2]);torch.cuda.set_rng_state_all(rng[3])
                        # Model/optimizer are unchanged only if interruption preceded
                        # optimizer.step; if the step itself failed, fall back to the
                        # last committed checkpoint, never claim exact unsaved recovery.
                        raise
                    state['global_step']+=1;state['batch_position']=min(start+len(group),len(batches));state['samples_processed']+=samples;state['tokens_processed']+=tokens;state['elapsed_s']=prior_elapsed+time.perf_counter()-started
                    optimizer_transition=False
                    state['peak_training_gpu_allocated_bytes']=max(state.get('peak_training_gpu_allocated_bytes',0),torch.cuda.max_memory_allocated())
                    m={k:sum(x[k] for x in parts)/len(parts) for k in parts[0]};step=state['global_step']
                    if step%cfg['training']['checkpoint_every_steps']==0 and state['batch_position']<len(batches):latest_checkpoint=checkpoints.save(run,model,tok,optimizer,scheduler,state,binding);checkpoints.prune_recovery(run,cfg['training']['keep_recent_recovery'])
                    retention=None
                    if step%cfg['training']['retention_every_steps']==0:
                        dev=read_jsonl(root/cfg['evaluation']['development_suite'])[:cfg['training']['periodic_retention_examples']]
                        actual=run_cases(root,local,model,tok,dev,'helpy',f'step_{step}',run/'periodic_development',{'run':run.name,'committed_step':step});retention={'cases':len(actual),'format_ok':sum(r['raw_helpy_format_ok'] for r in actual),'operational_failures':sum(r['operational_failure'] for r in actual),'semantic_status':'requires review; format is not correctness'};model.train()
                    recent=[m['loss']]+[h['loss'] for h in state.get('recent_losses',[])];recent=recent[:20];state['recent_losses']=[{'loss':x} for x in recent]
                    measured_resources=dict(resources(torch,root),gpu_peak_training_allocated_bytes=state['peak_training_gpu_allocated_bytes'])
                    elapsed=max(.001,state['elapsed_s']);dashboard.append(dict(m,epoch=state['epoch']+1,global_step=step,planned_steps=planned,progress_percent=100*step/planned,samples_processed=state['samples_processed'],tokens_processed=state['tokens_processed'],elapsed_s=elapsed,eta_s=(planned-step)*elapsed/step,moving_loss=sum(recent)/len(recent),gradient_norm=norm.item(),learning_rate=scheduler.get_last_lr()[0],samples_per_s=state['samples_processed']/elapsed,tokens_per_s=state['tokens_processed']/elapsed,latest_checkpoint=latest_checkpoint.name,latest_recoverable_step=checkpoints.verify(latest_checkpoint)['state']['global_step'],checkpoint_timestamp=read_json(latest_checkpoint/'COMPLETE.json')['timestamp'],resume_status='restored' if resumed else 'new',estimated_checkpoint_bytes=sum(f.stat().st_size for f in latest_checkpoint.iterdir() if f.is_file()),latest_retention=retention,resources=measured_resources))
                state['phase']='epoch_review_pending';state['elapsed_s']=prior_elapsed+time.perf_counter()-started
                latest_checkpoint=checkpoints.save(run,model,tok,optimizer,scheduler,state,binding)
            outcome=review_epoch(root,local,model,tok,run,state,latest_checkpoint,validation,collator,binding)
            if outcome['status']=='awaiting_semantic_review':
                atomic_json(run/'status.json',outcome);return dict(outcome,run=str(run.relative_to(root)),checkpoint=latest_checkpoint.name)
            epoch=state['epoch']+1;loss=outcome['validation']['assistant_token_nll'];entry={'epoch':epoch,'checkpoint':latest_checkpoint.name,'validation_loss':loss,'retention_passed':outcome['retention_passed'],'useful_improvement':outcome['useful_improvement'],'metrics_file':str((run/f'evaluation_epoch_{epoch}/reviewed_metrics.json').relative_to(root))};state['history'].append(entry);atomic_json(run/f'epoch_{epoch}.json',entry)
            previous=state['best_validation_loss']
            if previous is None or loss<previous:
                state['best_validation_loss']=loss;atomic_json(run/'best_validation.json',entry)
            if previous is None or loss<previous-cfg['training']['minimum_loss_delta']:state['plateau_epochs']=0
            else:state['plateau_epochs']+=1
            rank=[sum(g['candidate']['correct'] for g in outcome['gates']),sum(g['candidate']['explanation_correct'] for g in outcome['gates']),sum(g['candidate']['raw_format_ok'] for g in outcome['gates']),-loss]
            entry['retention_rank']=rank
            if outcome['retention_passed']:
                old=read_json(run/'best_retention.json') if (run/'best_retention.json').exists() else None
                if old is None or rank>old['retention_rank']:atomic_json(run/'best_retention.json',entry)
            fmt=next(g['candidate']['raw_format_ok'] for g in outcome['gates'] if g['condition']=='helpy');entry['helpy_format_count']=fmt
            old=read_json(run/'best_format.json') if (run/'best_format.json').exists() else None
            if old is None or fmt>old['helpy_format_count']:atomic_json(run/'best_format.json',entry)
            state['epoch']+=1;state['batch_position']=0;state['sampler']={'seed':cfg['seed']+state['epoch'],'epoch':state['epoch'],'order_sha256':digest(epoch_order(rows,cfg['seed'],state['epoch'],micro))}
            if not outcome['retention_passed']:state['phase']='rejected'
            elif state['epoch']>=epoch_budget or (state['epoch']>=2 and state['plateau_epochs']>=cfg['training']['early_stopping_patience']):state['phase']='complete'
            elif state['epoch']>=2:
                consent=root/'configs'/f'continue_{run.name}_epoch_{state["epoch"]+1}.json'
                state['phase']='awaiting_continuation'
                if consent.exists():
                    approval=read_json(consent);require(approval.get('approved') is True and approval.get('reviewer') and approval.get('metrics_sha256')==file_hash(run/f'evaluation_epoch_{state["epoch"]}/reviewed_metrics.json'),'Continuation must cite exact measured epoch evidence.');state['phase']='training'
            else:state['phase']='training'
            state['eligible']=bool(mode=='full' and state['epoch']>=2 and state['phase'] in ['complete','rejected'] and min(state['history'],key=lambda x:x['validation_loss'])['retention_passed'])
            state['elapsed_s']=prior_elapsed+time.perf_counter()-started;latest_checkpoint=checkpoints.save(run,model,tok,optimizer,scheduler,state,binding)
            dashboard.append({'epoch':epoch,'global_step':state['global_step'],'loss':loss,'validation_loss':loss,'latest_retention':outcome,'resources':resources(torch,root)})
            atomic_json(run/'status.json',{'status':state['phase'],'completed_epochs':state['epoch'],'history':state['history'],'latest_checkpoint':latest_checkpoint.name})
            if state['phase'] in ['complete','rejected','awaiting_continuation']:break
        return {'run':str(run.relative_to(root)),'state':state,'status':state['phase']}
    except (KeyboardInterrupt,RuntimeError) as exc:
        # The latest atomic checkpoint is the recovery authority. A partial or
        # uncertain optimizer update is not serialized as a completed step.
        safe_checkpoint=None
        if isinstance(exc,KeyboardInterrupt) and not locals().get('optimizer_transition',False):
            try:
                if model is not None and 'state' in locals() and 'optimizer' in locals():safe_checkpoint=str(checkpoints.save(run,model,tok,optimizer,scheduler,state,binding))
            except Exception as save_error:safe_checkpoint='Safe save failed: '+str(save_error)
        if run is not None:atomic_json(run/'interruption.json',{'type':type(exc).__name__,'message':str(exc),'graceful_save':safe_checkpoint,'recovery':'Use the latest COMPLETE checkpoint; unsaved updates may need replay. No automatic restart.'})
        raise
    finally:
        if model is not None:del model
        gc.collect();torch.cuda.empty_cache()

def train(root,cfg,mode,start_new=False,resume='auto'):
    # OS-held lock automatically releases on process death; no stale PID guessing.
    import fcntl
    configure_cache(root)
    path=Path(root)/'outputs/runtime/training.lock';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+') as lock:
        try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('A V2 training operation already holds the project lock. Do not start another kernel on the same run.')
        try:return _train(root,cfg,mode,start_new,resume)
        finally:fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
