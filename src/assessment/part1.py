"""Required Part 1 validation generations; small, explicit, resumable fresh execution."""
from pathlib import Path
import json, math, statistics
from ..common import read_json, atomic_json, file_hash, require

def evaluate_validation(root,cfg,model,tok,selection):
    from .generation import validation_cases,run_cases
    from rouge_score.rouge_scorer import RougeScorer
    cases=validation_cases(root,cfg)[:3]
    require(len(cases)==3,'Three validation examples are required')
    records=run_cases(root,cfg,model,tok,cases,'helpy','selected',Path(root)/'outputs/assessment/part1_validation',selection['manifest_sha256'])
    scorer=RougeScorer(['rougeL'],use_stemmer=True)
    scores=[scorer.score(c['reference'],r['content'])['rougeL'].fmeasure for c,r in zip(cases,records)]
    metrics={'validation':selection['validation'],'rougeL_mean':statistics.mean(scores),'rougeL_sample_std':statistics.stdev(scores),'n':len(scores),
        'raw_format_count':sum(r['raw_helpy_format_ok'] for r in records),'operational_failures':sum(r['operational_failure'] for r in records),
        'notice':'ROUGE-L compares complete Helpy reference targets and new raw model content on three validation cases. This small mandatory sample and validation perplexity do not establish mathematical accuracy.'}
    atomic_json(Path(root)/'outputs/assessment/part1_validation/metrics.json',metrics)
    for case,record,s in zip(cases,records,scores):
        print('\nInstruction:',case['query'],'\nExpected answer:',case['expected_final_answer'],'\nExpected explanation:',case['reference'],'\nActual generated output:',record['content'],'\nROUGE-L:',s,'\nRaw format:',record['raw_helpy_format_ok'])
    print(json.dumps(metrics,indent=2));return records,metrics

def training_curves(root):
    """Plot immutable observed optimizer records and the two epoch validation losses."""
    import matplotlib.pyplot as plt
    from ..common import read_jsonl
    root=Path(root);pointer=read_json(root/'outputs/runs/full_active.json');run=root/pointer['run'];log=root/'logs'/(run.name+'.jsonl')
    require(log.exists(),'Missing recorded optimizer log: '+str(log))
    by_step={}
    for row in read_jsonl(log):
        if 'learning_rate' in row and 'loss' in row:bystep=row['global_step'];by_step[bystep]=row
    require(bool(by_step),'No actual optimizer-loss measurements')
    epochs=[read_json(p) for p in sorted(run.glob('epoch_*.json')) if p.stem.removeprefix('epoch_').isdigit()]
    fig,axes=plt.subplots(1,2,figsize=(11,3.5),constrained_layout=True)
    rows=[by_step[k] for k in sorted(by_step)]
    axes[0].plot([r['global_step'] for r in rows],[r['loss'] for r in rows],alpha=.65,color='#117d91');axes[0].set(title='Observed training objective',xlabel='Optimizer update',ylabel='Weighted adaptation/replay/KL objective')
    axes[1].plot([r['epoch'] for r in epochs],[r['validation_loss'] for r in epochs],marker='o',color='#b55b21');axes[1].set(title='Joint held-out validation CE',xlabel='Completed epoch',ylabel='Assistant-token validation NLL',xticks=[r['epoch'] for r in epochs])
    folder=root/'outputs/assessment/part1_validation';folder.mkdir(parents=True,exist_ok=True);fig.savefig(folder/'loss_curves.png',dpi=160);fig.savefig(folder/'loss_curves.svg');plt.show();plt.close(fig)
    return {'optimizer_records':len(rows),'epochs':len(epochs),'log_sha256':file_hash(log),'notice':'Training objective and validation CE have different objectives; do not compare absolute scales as if identical.'}
