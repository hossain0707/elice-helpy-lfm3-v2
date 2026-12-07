"""Submission audit: implementation is distinct from observed execution and semantic review."""
from pathlib import Path
from ..common import read_json,read_jsonl,atomic_json,digest,file_hash

def notebook_status(root,namespace):
    root=Path(root);requirements=[]
    def add(name,passed,evidence):requirements.append({'requirement':name,'status':'✓ Verified' if passed else 'Pending verification','evidence':evidence})
    proofpath=root/'reports/completed_training_verification.json'
    proof=read_json(proofpath) if proofpath.exists() else {}
    add('Part 1 two complete epochs',proof.get('completed_optimizer_epochs',0)>=2,'reports/completed_training_verification.json')
    add('Exact minimum-loss checkpoint verified and in memory',bool(namespace.get('fine_tuned_model') is not None and namespace.get('tokenizer') is not None and namespace.get('ASSESSMENT_LOADED_SHA')),'outputs/assessment/selected_checkpoint.json; current kernel objects')
    add('Required three validation generations and ROUGE-L',len(namespace.get('validation_generations',[]))>=3,'outputs/assessment/part1_validation/')
    add('Part 2 five actual full traces',len(namespace.get('part2_records',[]))>=5,'outputs/assessment/part2/records.jsonl')
    add('Part 2 semantic/workflow review',namespace.get('part2_summary',{}).get('semantic_review_complete',False),'outputs/assessment/part2/semantic_reviews.json')
    add('Part 3 all 15 executed and honestly reviewed',len(namespace.get('results',[]))==15 and namespace.get('part3_summary',{}).get('semantic_review_complete',False),'outputs/assessment/part3/')
    add('Part 3 two visible metric charts',all((root/'outputs/assessment/part3'/p).exists() for p in ['accuracy.png','latency.png']) and namespace.get('part3_summary',{}).get('semantic_review_complete',False),'Accuracy chart is withheld until semantic review')
    demos=namespace.get('part4_records',[])
    live_edits=sum(r.get('status')=='model_revision' for r in demos)
    add('Part 4 at least two actual integrated revisions',live_edits>=2,'Skipped-budget records are not counted as successful editor demonstrations')
    add('Part 4 paired semantic review',namespace.get('part4_summary',{}).get('semantic_review_complete',False) and namespace.get('part4_baseline_summary',{}).get('semantic_review_complete',False),'Both baseline and editor judgments required')
    add('Reflections 0–4 recorded from current evidence',all((root/'outputs/assessment'/f'reflection_{i}.json').exists() for i in range(5)) and all(namespace.get(k,{}).get('semantic_review_complete',False) for k in ['part2_summary','part3_summary','part4_summary']),'New runtime failures/successes need actual semantic review before final editorial sign-off')
    license_path=root/'reports/license_eligibility_review.json'
    license_review=read_json(license_path) if license_path.exists() else {}
    license_verified=license_review.get('assessment_eligibility_confirmed') is True and bool(license_review.get('reviewer') and license_review.get('supporting_evidence'))
    add('LFM custom-license eligibility under Elice open-source requirement',license_verified,'reports/license_eligibility_review.json must cite actual eligibility evidence; custom license is not presumed OSI-approved')
    clean_path=root/'reports/clean_execution_verification.json'
    clean=read_json(clean_path) if clean_path.exists() else {}
    saved=read_json(root/'Helpy_LFM3_V2_Fine_Tuning.ipynb')
    source_digest=digest([{'type':c['cell_type'],'source':''.join(c['source'])} for c in saved['cells']])
    record_hashes={name:file_hash(root/'outputs/assessment'/name/'records.jsonl') for name in ['part2','part3','part4_baseline','part4'] if (root/'outputs/assessment'/name/'records.jsonl').exists()}
    clean_verified=(clean.get('restart_kernel_run_all_verified') is True and clean.get('notebook_source_digest')==source_digest and clean.get('records_sha256')==record_hashes and bool(clean.get('reviewer') and clean.get('method')))
    add('Restart Kernel / Run All completed and saved',clean_verified,'requires saved-output review in reports/clean_execution_verification.json bound to current notebook source and records')
    report={'requirements':requirements,'verdict':'NOT READY' if any(r['status']!='✓ Verified' for r in requirements) else 'READY',
        'notice':'This audit does not certify unsupported CPU/backend compatibility or independent human scoring. No model work or publishing is started.'}
    atomic_json(root/'reports/assessment_submission_status.json',report);return report
