"""CPU extrapolation from measured pilot logs, never a promised training runtime."""
from pathlib import Path
from ..common import atomic_json,file_hash,read_json,read_jsonl,require

def estimate(root,selected):
    cfg=selected['configuration'];data=read_json(Path(root)/'data/processed/frozen_manifest.json');rows=read_jsonl(Path(root)/'data/train/encoded.jsonl');r=selected['measured_resources'];speed=r['last_observed_tokens_per_s'];require(speed and speed>0,'No actual pilot throughput; cannot authorize full training from guesses.')
    supervised_and_prompt_tokens=sum(len(x['input_ids']) for x in rows);epochs=cfg['training']['epochs'];training_seconds=supervised_and_prompt_tokens*epochs/speed
    run=Path(root)/selected['run'];epoch=selected['metrics']['epoch'];val=read_json(run/f'evaluation_epoch_{epoch}/validation.json');validation_seconds=val['elapsed_s']/val['examples']*data['validation']*epochs
    records=[]
    for path in (run/f'evaluation_epoch_{epoch}').glob('candidate_*.jsonl'):records.extend(read_jsonl(path))
    generation_seconds=sum(r['latency_s'] for r in records)*epochs
    checkpoint_dir=run/selected['metrics']['checkpoint'];checkpoint_bytes=sum(p.stat().st_size for p in checkpoint_dir.iterdir() if p.is_file());save_count=(len(rows)*epochs//max(1,cfg['training']['microbatch']*cfg['training']['gradient_accumulation']*cfg['training']['checkpoint_every_steps']))+epochs
    result={'approximate_training_hours':training_seconds/3600,'approximate_epoch_validation_hours':validation_seconds/3600,'approximate_epoch_generation_hours':generation_seconds/3600,'approximate_combined_hours':(training_seconds+validation_seconds+generation_seconds)/3600,'observed_checkpoint_bytes':checkpoint_bytes,'estimated_gross_checkpoint_write_bytes':checkpoint_bytes*save_count,'estimated_retained_checkpoint_bytes':checkpoint_bytes*(epochs+cfg['training']['keep_recent_recovery']+4),'observed_peak_allocated_gpu_bytes':r['peak_allocated_gpu_bytes'],'dataset_sha256':file_hash(Path(root)/'data/processed/frozen_manifest.json'),'selected_pilot':selected['mode'],'limitations':'Small-subset throughput extrapolation; caching, sequence mixtures, validation scaling, periodic generation and actual checkpoint overhead can change runtime. Manual semantic-review wall time is excluded. Not a measured full-run result.'}
    atomic_json(Path(root)/'reports/feasibility_estimate.json',result);return result
