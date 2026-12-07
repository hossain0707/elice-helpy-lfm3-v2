"""Public notebook-stage entry points. No import-time external side effects."""
from pathlib import Path
import copy,gc,json,shutil
from .training.pilot_design import suffix,mode_name
from .common import atomic_json,check_receipt,configure_cache,digest,file_hash,read_json,read_jsonl,receipt,require

def baseline(root,cfg):
    configure_cache(root)
    from .training.model import load_base,load_tokenizer
    from .training.engine import seed_all
    from .data.tokenization import Collator
    from .evaluation.protocol import verify_protocol
    from .evaluation.generation import run_cases,validation_loss,validation_cases
    import torch
    check_receipt(root,'dataset_freeze');verify_protocol(root,cfg);seed_all(cfg['seed']);model=None
    try:
        model=load_base(root,cfg);tok=load_tokenizer(root,cfg);cases=read_jsonl(Path(root)/cfg['evaluation']['development_suite'])+validation_cases(root,cfg);folder=Path(root)/'outputs/generations/baseline'
        manifest=read_json(Path(root)/'data/processed/frozen_manifest.json');require(manifest['tokenization_sha256']==digest(cfg['tokenization']),'Frozen serialization differs from current configuration.');identity={'base':cfg['model'],'data':digest(manifest),'original_unadapted':True}
        for condition in ['native','helpy']:run_cases(root,cfg,model,tok,cases,condition,'baseline',folder,identity)
        pilot_path=folder/'pilot_validation_loss.json'
        if not pilot_path.exists():atomic_json(pilot_path,validation_loss(model,read_jsonl(Path(root)/'data/validation/encoded.jsonl')[:cfg['pilot']['validation_examples']],Collator(tok.pad_token_id)))
        path=folder/'validation_loss.json'
        if not path.exists():atomic_json(path,validation_loss(model,read_jsonl(Path(root)/'data/validation/encoded.jsonl'),Collator(tok.pad_token_id)))
        return receipt(root,'baseline_generation','passed',{'development_cases':len(cases),'conditions':['native','helpy'],'semantic_review':'pending; generated output is not a correctness judgment'},artifacts=[path]+list(folder.glob('baseline_*.jsonl')))
    finally:
        if model is not None:del model
        gc.collect();torch.cuda.empty_cache()

def review_baseline(root,cfg):
    from .evaluation.scoring import reviewed,summarize
    from .evaluation.protocol import verify_protocol
    check_receipt(root,'baseline_generation');verify_protocol(root,cfg);folder=Path(root)/'outputs/generations/baseline';summary={}
    for condition in ['native','helpy']:
        path=folder/f'baseline_{condition}.jsonl';records=reviewed(read_jsonl(path),path.with_suffix('.reviews.json'))
        summary[condition]={'development':summarize([r for r in records if not r['id'].startswith('VAL:')]),'validation_sample':summarize([r for r in records if r['id'].startswith('VAL:')]),'records_sha256':file_hash(path),'judgments_sha256':file_hash(path.with_suffix('.reviews.json'))}
    dest=Path(root)/'reports/baseline_evaluation_report.json';atomic_json(dest,summary)
    return receipt(root,'baseline_review','passed',{'summary':summary,'not_a_general_capability_certification':True},artifacts=[dest]+list(folder.glob('*.reviews.json')))

def run_training(root,cfg,mode,start_new=False,resume='auto'):
    from .training.engine import train
    if mode=='full':
        from .training.authorization import full_training_authorization
        authorization=full_training_authorization(root,cfg)
        if authorization['kind']=='passed_pilot_gate':
            approved=read_json(Path(root)/'configs'/('selected_training_config'+suffix(cfg)+'.json'))
            require(approved.get('pilot_gate_sha256')==file_hash(Path(root)/'outputs/stages'/('pilot_gate'+suffix(cfg)+'.json')),'Selected pilot configuration is stale.')
            selected=approved['configuration'];require(selected['model']==cfg['model'] and selected['tokenization']==cfg['tokenization'],'Selected training configuration changes pinned model/template.')
            cfg=selected
        atomic_json(Path(root)/'outputs/runs/full_training_authorization.json',authorization)
    result=train(root,cfg,mode,start_new,resume)
    status='passed' if result['status'] in ['complete','already_complete'] or result.get('state',{}).get('eligible') is True else 'blocked'
    return receipt(root,mode_name(mode,cfg)+'_training',status,result)

def pilot_gate(root,cfg):
    reports=[]
    for mode in ['pilot_replay','pilot_kl'][:cfg['pilot']['principal_configurations']]:
        pointer=Path(root)/'outputs/runs'/f'{mode_name(mode,cfg)}_active.json';require(pointer.exists(),'Missing planned pilot: '+mode)
        run=Path(root)/read_json(pointer)['run'];status=read_json(run/'status.json');require(status['status'] in ['complete','rejected'],'Pilot still running or waiting for semantic review.')
        entry=read_json(run/'best_validation.json');metrics=read_json(Path(root)/entry['metrics_file'])
        logpath=Path(root)/'logs'/f'{run.name}.jsonl';logs=read_jsonl(logpath) if logpath.exists() else [];steps=[r for r in logs if 'tokens_per_s' in r]
        measured={'peak_allocated_gpu_bytes':max((r.get('resources',{}).get('gpu_peak_allocated_bytes',0) for r in logs),default=0),'last_observed_tokens_per_s':steps[-1]['tokens_per_s'] if steps else None,'last_observed_samples_per_s':steps[-1]['samples_per_s'] if steps else None,'observed_attempts':len({r.get('attempt_id') for r in logs}),'note':'Includes measured monitoring/generation overhead; not a guaranteed full-run throughput.'}
        reports.append({'mode':mode,'run':str(run.relative_to(root)),'retention_passed':metrics['retention_passed'],'useful_improvement':metrics['useful_improvement'],'metrics':metrics,'metrics_sha256':file_hash(Path(root)/entry['metrics_file']),'measured_resources':measured,'configuration':read_json(run/'config.json')})
    eligible=[r for r in reports if r['retention_passed'] and r['useful_improvement']]
    report_path=Path(root)/'reports'/('pilot_evaluation_report'+suffix(cfg)+'.json')
    approval_path=Path(root)/'configs'/('pilot_selection_approval'+suffix(cfg)+'.json')
    if not eligible:
        report={'status':'failed','pilots':reports,'selected_mode':None,'reason':'No pilot meets frozen retention and useful-improvement criteria. No selection approval may override this failure.'}
        atomic_json(report_path,report)
        return receipt(root,'pilot_gate'+suffix(cfg),'blocked',report,artifacts=[report_path])
    if not approval_path.exists():
        report={'status':'awaiting_selection_review','pilots':reports,'selected_mode':None,'approval_path':str(approval_path.relative_to(root)),'notice':'At least one pilot passed measured criteria; resource projection and exact metrics-bound selection review are still required. No full training has started.'}
        atomic_json(report_path,report)
        return receipt(root,'pilot_gate'+suffix(cfg),'pending',report,artifacts=[report_path])
    approval=read_json(approval_path)
    require(approval.get('reviewer') and approval.get('selection_reason'),'Pilot selection needs reasoned review of measured memory, throughput, loss and capability comparisons.')
    require(approval.get('metrics_sha256')=={r['mode']:r['metrics_sha256'] for r in reports},'Pilot approval must bind to the exact completed candidate metrics.')
    selected=next((r for r in eligible if r['mode']==approval.get('selected_mode')),None)
    if selected:
        from .training.feasibility import estimate
        selected['full_run_projection']=estimate(root,selected)
        require(approval.get('resource_projection_accepted') is True,'Review actual pilot resources and reports/feasibility_estimate.json before accepting full training feasibility.')
    report={'status':'passed' if selected else 'failed','pilots':reports,'selected_mode':selected['mode'] if selected else None,'approval':approval,'notice':'No success is inferred from validation loss alone; pilot adapters are never used as full-run initialization.'};path=report_path;atomic_json(path,report)
    result=receipt(root,'pilot_gate'+suffix(cfg),'passed' if selected else 'blocked',report,artifacts=[path])
    if selected:atomic_json(Path(root)/'configs'/('selected_training_config'+suffix(cfg)+'.json'),{'configuration':selected['configuration'],'pilot_gate_sha256':file_hash(Path(root)/'outputs/stages'/('pilot_gate'+suffix(cfg)+'.json')),'reviewer':approval['reviewer']})
    return result

def compare_select(root,cfg):
    pointer=read_json(Path(root)/'outputs/runs/full_active.json');run=Path(root)/pointer['run'];status=read_json(run/'status.json');epochs=sorted(run.glob('epoch_*.json'));rows=[read_json(p) for p in epochs]
    require(rows,'No completed and reviewed epoch exists to compare.')
    minimum=min(rows,key=lambda r:r['validation_loss']);require(read_json(run/'best_validation.json')['checkpoint']==minimum['checkpoint'],'Best-validation pointer does not match the actual minimum.')
    eligible=len(rows)>=2 and minimum['retention_passed'] and status['status'] in ['complete','rejected']
    report={'epochs':rows,'run_stop_status':status['status'],'minimum_two_completed_epochs_met':len(rows)>=2,'minimum_validation_checkpoint':minimum,'best_capability_checkpoint':read_json(run/'best_retention.json') if (run/'best_retention.json').exists() else None,'best_format_checkpoint':read_json(run/'best_format.json') if (run/'best_format.json').exists() else None,'assessed_candidate_eligible':eligible,'selection_conflict':not eligible,'rule':'No silent substitution if the minimum-loss checkpoint fails retention or fewer than two epochs completed. A later rejected epoch does not erase an earlier eligible actual minimum-loss checkpoint after the run completed >=2 epochs. A base reference is not a fine-tuned assessment submission.','run':str(run.relative_to(root))}
    atomic_json(Path(root)/'reports/checkpoint_comparison.json',report)
    if eligible:atomic_json(run/'selected.json',minimum);atomic_json(Path(root)/'models/selected/selection.json',{'run':str(run.relative_to(root)),'checkpoint':minimum['checkpoint'],'configuration':str((run/'config.json').relative_to(root)),'dataset_manifest':str((run/'dataset_manifest.json').relative_to(root)),'selection_report_sha256':file_hash(Path(root)/'reports/checkpoint_comparison.json')})
    return receipt(root,'selection','passed' if eligible else 'blocked',report,artifacts=[Path(root)/'reports/checkpoint_comparison.json'])

def load_selected(root,cfg):
    from peft import PeftModel
    from .training.model import load_base,load_tokenizer
    from .training.checkpoints import verify
    check_receipt(root,'selection');selection=read_json(Path(root)/'models/selected/selection.json');path=Path(root)/selection['run']/selection['checkpoint'];verify(path)
    return PeftModel.from_pretrained(load_base(root,cfg),str(path),is_trainable=False).eval(),load_tokenizer(root,cfg),selection

def final_evaluation(root,cfg):
    configure_cache(root)
    from .evaluation.protocol import verify_protocol
    from .evaluation.generation import run_cases,validation_loss,validation_cases
    from .training.model import load_base,load_tokenizer
    from .data.tokenization import Collator
    import torch
    check_receipt(root,'selection');verify_protocol(root,cfg);cases=read_jsonl(Path(root)/cfg['evaluation']['final_suite']);folder=Path(root)/'outputs/generations/final';model=None
    # Held-out answers are exposed only after selection is fixed. Reentry resumes
    # identical missing cases and cannot replace a candidate using these scores.
    try:
        model=load_base(root,cfg);tok=load_tokenizer(root,cfg)
        for condition in ['native','helpy']:run_cases(root,cfg,model,tok,cases,condition,'original',folder,{'base':cfg['model']})
        del model;model=None;gc.collect();torch.cuda.empty_cache()
        model,tok,selection=load_selected(root,cfg)
        for condition in ['native','helpy']:run_cases(root,cfg,model,tok,cases,condition,'selected',folder,selection)
        val=validation_cases(root,cfg);run_cases(root,cfg,model,tok,val,'helpy','selected_validation',folder,selection)
        path=folder/'selected_validation_loss.json'
        if not path.exists():atomic_json(path,validation_loss(model,read_jsonl(Path(root)/'data/validation/encoded.jsonl'),Collator(tok.pad_token_id)))
        return receipt(root,'final_generation','passed',{'cases':len(cases),'semantic_review':'pending; final evaluation cannot choose another checkpoint','actual_new_generation_upper_bound':4*len(cases)+len(val)},artifacts=list(folder.glob('*.jsonl'))+[path])
    finally:
        if model is not None:del model
        gc.collect();torch.cuda.empty_cache()

def score_final(root,cfg):
    from .evaluation.scoring import reviewed,summarize,paired_gate
    from .evaluation.protocol import verify_protocol
    check_receipt(root,'final_generation');protocol=verify_protocol(root,cfg)['protocol'];folder=Path(root)/'outputs/generations/final';comparisons=[]
    for condition in ['native','helpy']:
        arrays=[]
        for label in ['original','selected']:
            path=folder/f'{label}_{condition}.jsonl';arrays.append(reviewed(read_jsonl(path),path.with_suffix('.reviews.json')))
        comparisons.append(paired_gate(*arrays,protocol,condition))
    path=folder/'selected_validation_helpy.jsonl';val=reviewed(read_jsonl(path),path.with_suffix('.reviews.json'))
    report={'comparisons':comparisons,'selected_validation_sample':summarize(val),'perplexity':read_json(folder/'selected_validation_loss.json'),'capability_retention_confirmation_passed':all(r['passed'] for r in comparisons),'selection_changed_by_final_test':False,'not_universal_preservation':True}
    dest=Path(root)/'reports/final_capability_report.json';atomic_json(dest,report)
    return receipt(root,'final_review','passed' if report['capability_retention_confirmation_passed'] else 'blocked',report,artifacts=[dest]+list(folder.glob('*.reviews.json')))

def export(root,cfg,verify_reload=False):
    configure_cache(root)
    from .training.checkpoints import verify
    check_receipt(root,'selection');check_receipt(root,'final_review');selection=read_json(Path(root)/'models/selected/selection.json');source=Path(root)/selection['run']/selection['checkpoint'];verify(source)
    folder=Path(root)/'models/selected/export';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'manifest.json').exists():
        old=read_json(folder/'manifest.json')
        for name,h in old['files'].items():require((folder/name).is_file() and file_hash(folder/name)==h,'Protected existing export is corrupt; inspect before attempting any repair.')
        require(read_json(folder/'MODEL_IDENTITY.json')['selection']==selection,'Protected export belongs to another selection. Choose a distinct explicit export version; never overwrite.')
    names=['adapter_model.safetensors','adapter_config.json','tokenizer.json','tokenizer_config.json','chat_template.jinja','special_tokens_map.json']
    for name in names:
        if (source/name).is_file():shutil.copyfile(source/name,folder/name)
    for src,name in [(Path(root)/selection['configuration'],'training_config.json'),(Path(root)/selection['dataset_manifest'],'dataset_manifest.json'),(Path(root)/'reports/final_capability_report.json','evaluation_report.json'),(Path(root)/'models/base/manifest.json','base_manifest.json'),(Path(root)/'outputs/environment/runtime_manifest.json','environment_manifest.json'),(Path(root)/'configs/requirements.observed.lock','requirements.observed.lock'),(Path(root)/'configs/source_approvals.json','source_approvals.json'),(Path(root)/'reports/downloaded_sources.json','dataset_sources.json')]:shutil.copyfile(src,folder/name)
    for name in ['LICENSE','README.md']:
        src=Path(root)/'models/base/source_review'/name
        if src.exists():shutil.copyfile(src,folder/('BASE_'+name))
    atomic_json(folder/'MODEL_IDENTITY.json',{'base':cfg['model'],'selection':selection,'modified':'LoRA adaptation; base weights not bundled or modified','license':'LFM Open License v1.0; retain original terms and notices'})
    hashes={p.name:file_hash(p) for p in folder.iterdir() if p.is_file() and p.name!='manifest.json'};atomic_json(folder/'manifest.json',{'files':hashes})
    for name,h in hashes.items():require(file_hash(folder/name)==h,'Export integrity mismatch.')
    reload_verified=False
    if verify_reload:
        import torch
        from peft import PeftModel
        from transformers import AutoTokenizer
        from .training.model import load_base,load_tokenizer
        tok=load_tokenizer(root,cfg);original=None;reloaded=None
        try:
            exported_tok=AutoTokenizer.from_pretrained(str(folder),local_files_only=True,trust_remote_code=False)
            require(exported_tok.chat_template==tok.chat_template and exported_tok.eos_token_id==tok.eos_token_id and exported_tok.pad_token_id==tok.pad_token_id,'Exported tokenizer/template identity differs.')
            require(exported_tok.encode('Checkpoint compatibility probe')==tok.encode('Checkpoint compatibility probe'),'Exported tokenizer changes probe token IDs.')
            original,_,_=load_selected(root,cfg);batch=tok('Checkpoint compatibility probe',return_tensors='pt');batch={k:v.to('cuda') for k,v in batch.items()}
            with torch.inference_mode():a=original(**batch,use_cache=False).logits[:,-1].cpu()
            del original;original=None;gc.collect();torch.cuda.empty_cache();reloaded=PeftModel.from_pretrained(load_base(root,cfg),str(folder),is_trainable=False).eval()
            with torch.inference_mode():b=reloaded(**batch,use_cache=False).logits[:,-1].cpu()
            require(torch.equal(a,b),'Reloaded export logits differ from selected checkpoint.');reload_verified=True
        finally:
            if original is not None:del original
            if reloaded is not None:del reloaded
            gc.collect();torch.cuda.empty_cache()
    result={'folder':str(folder.relative_to(root)),'files':hashes,'reload_logits_verified':reload_verified,'next_action':'Do not publish automatically. Review licenses, final results and assessment integration.'}
    return receipt(root,'export','passed' if reload_verified else 'blocked',result,artifacts=[folder/'manifest.json'])
