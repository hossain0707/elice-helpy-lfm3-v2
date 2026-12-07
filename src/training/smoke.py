"""Manual-only real optimizer and save/restore equivalence checks on a fresh adapter."""
from pathlib import Path
import copy,gc,datetime
from ..common import atomic_json,check_receipt,configure_cache,digest,file_hash,read_json,read_jsonl,receipt,require
from .model import load_base,load_tokenizer,fresh_adapter
from .engine import seed_all,build_optimizer,to_device
from .objective import retention_loss
from . import checkpoints
from .pilot_design import suffix
from ..data.tokenization import Collator
from ..monitoring.resources import resources

def smoke(root,cfg):
    configure_cache(root)
    stage_name='smoke'+suffix(cfg)
    report_path=Path(root)/'reports'/('smoke_test_report'+suffix(cfg)+'.json')
    import torch
    check_receipt(root,'dataset_freeze');check_receipt(root,'baseline_generation')
    smoke_binding=digest({'configuration':cfg,'frozen_manifest':file_hash(Path(root)/'data/processed/frozen_manifest.json')})
    existing=Path(root)/'outputs/stages'/(stage_name+'.json')
    if existing.exists():
        old=read_json(existing)
        if old['status']=='passed' and old.get('binding')==smoke_binding:return check_receipt(root,stage_name,smoke_binding)
    root=Path(root);folder=root/'models/smoke'/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');folder.mkdir(parents=True,exist_ok=False)
    checks=[];model=None;actual_updates=0
    def note(name,passed,expected,actual):checks.append({'test':name,'expected':expected,'actual':actual,'status':'passed' if passed else 'failed'})
    try:
        seed_all(cfg['seed']);model=load_base(root,cfg);tok=load_tokenizer(root,cfg);rows=read_jsonl(root/'data/train/encoded.jsonl')
        adapt=next(r for r in rows if r['kind']=='adaptation');replay=next(r for r in rows if r['kind']=='replay');collator=Collator(tok.pad_token_id);batch=to_device(collator([adapt,replay]))
        note('padding_and_labels',bool((batch['labels'][batch['attention_mask']==0]==-100).all().item()),'Padding is ignored and both row types have assistant labels.',{'lengths':[adapt['length'],replay['length']]})
        with torch.no_grad():before=model(input_ids=batch['input_ids'],attention_mask=batch['attention_mask'],use_cache=False).logits.detach().cpu()
        model=fresh_adapter(model,cfg,root)
        # A four-update optimizer test must use a nonzero first learning rate.
        # The assessed training schedule remains unchanged.
        optimizer_cfg=copy.deepcopy(cfg);optimizer_cfg['training']['warmup_ratio']=0.
        optimizer,scheduler=build_optimizer(model,optimizer_cfg,4)
        trainable={n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
        note('base_parameters_frozen',all('lora_' in n for n,p in model.named_parameters() if p.requires_grad),'Only reviewed LoRA parameters train.',sum(p.numel() for p in model.parameters() if p.requires_grad))
        local=copy.deepcopy(cfg)
        if cfg['pilot']['principal_configurations']==2:require(local['loss']['kl_weight']>0,'The two-condition pilot requires a positive KL candidate weight; otherwise document the replay-only alternative and choose one configuration.')
        def update():
            nonlocal actual_updates
            model.train();optimizer.zero_grad(set_to_none=True);loss,m=retention_loss(model,dict(batch),local)
            require(torch.isfinite(loss).item() and m['kl_loss']>=-1e-5,'Nonfinite/negative KL or supervised loss.')
            loss.backward();grads=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            require(grads and all(torch.isfinite(g).all().item() for g in grads) and any(g.abs().sum().item()>0 for g in grads),'Finite nonzero adapter gradients required.')
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.);optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True);actual_updates+=1;return m
        metrics=update();note('forward_backward_optimizer',True,'Finite CE/KL and nonzero finite gradients; one real optimizer update.',metrics)
        require(any(not torch.equal(trainable[n],p.detach().cpu()) for n,p in model.named_parameters() if p.requires_grad),'Adapter parameters did not update.')
        note('adapter_updated',True,'At least one adapter tensor changes; base remains frozen.','observed')
        manifest=read_json(root/'data/processed/frozen_manifest.json');binding=checkpoints.identity(root,cfg,manifest);binding['mode']='smoke'
        state={'global_step':1,'epoch':0,'batch_position':1,'sampler':{'order':[adapt['id'],replay['id']]},'history':[metrics],'best_validation_loss':None,'plateau_epochs':0,'phase':'smoke'}
        saved=checkpoints.save(folder,model,tok,optimizer,scheduler,state,binding);checkpoints.verify(saved,binding)
        note('checkpoint_integrity',True,'Atomic marker and all file hashes verify.',saved.name)
        update();expected={n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
        restored=checkpoints.restore(saved,model,optimizer,scheduler,binding);require(restored==state,'Control state did not restore.')
        update();max_difference=max((p.detach().cpu()-expected[n]).abs().max().item() for n,p in model.named_parameters() if p.requires_grad)
        note('resume_next_update_equivalence',max_difference<=cfg['smoke']['resume_tolerance'],'Same batch and restored optimizer/scheduler/RNG reproduce next update within predefined tolerance.',max_difference)
        model.eval()
        with torch.no_grad(),model.disable_adapter():after=model(input_ids=batch['input_ids'],attention_mask=batch['attention_mask'],use_cache=False).logits.detach().cpu()
        delta=(before-after).abs().max().item();note('adapter_disabled_base_restoration',delta<=cfg['smoke']['base_tolerance'],'Adapter-disabled base logits match original same-context logits.',delta)
        note('frozen_base_gradients',all(p.grad is None for n,p in model.named_parameters() if 'lora_' not in n),'No base-parameter gradients.','checked all parameters')
        # Corrupt an isolated temporary checkpoint copy; never modify the valid one.
        import tempfile,shutil
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            shutil.copytree(saved,Path(tmp)/'corrupt');(Path(tmp)/'corrupt/adapter_config.json').write_text('corrupt')
            rejected=False
            try:checkpoints.verify(Path(tmp)/'corrupt',binding)
            except RuntimeError:rejected=True
            note('corruption_rejected',rejected,'Corrupt recovery artifact is never restored.',rejected)
        report={'status':'passed' if all(x['status']=='passed' for x in checks) else 'failed','checks':checks,'actual_optimizer_updates':actual_updates,'kl_executed':local['loss']['kl_weight']>0,'weights_reused_for_training':False,'resources':resources(torch,root),'run':str(folder.relative_to(root)),'identity':binding,'limitations':'Tests one batch and a short restore branch. Abrupt crashes, OOM recovery and full-run performance still require measured evidence; no claim of exact recovery from an unsaved step.'}
    except BaseException as exc:
        report={'status':'failed','checks':checks,'actual_optimizer_updates':actual_updates,'error_type':type(exc).__name__,'error':str(exc),'weights_reused_for_training':False}
        atomic_json(report_path,report);receipt(root,stage_name,'blocked',report,artifacts=[report_path]);raise
    finally:
        if model is not None:del model
        gc.collect();torch.cuda.empty_cache()
    path=report_path;atomic_json(path,report)
    return receipt(root,stage_name,'passed' if report['status']=='passed' else 'blocked',report,binding=smoke_binding,artifacts=[path])
