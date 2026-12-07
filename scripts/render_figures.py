"""Create editable, numerical-evidence-derived release figures (CPU only)."""
from pathlib import Path
import os,sys,json,statistics,csv
os.environ['MPLBACKEND']='Agg'
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];G=ROOT;sys.path.insert(0,str(G))
from src.common import read_json,read_jsonl,atomic_json
D=G/'docs/figures';D.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
 fig.savefig(D/(name+'.png'),dpi=180,bbox_inches='tight');fig.savefig(D/(name+'.svg'),bbox_inches='tight');plt.close(fig)
lengths=read_json(G/'evidence/token_lengths.json');source=read_json(G/'evidence/dataset_resource_measurements.json')['train']['by_source']
fig,ax=plt.subplots(1,2,figsize=(11,3.7),constrained_layout=True)
for name in ['train','validation']:ax[0].hist(lengths[name]['lengths'],bins=24,alpha=.65,label=name)
ax[0].axvline(512,color='#b45c40',ls='--');ax[0].set(title='Actual retained sequence lengths',xlabel='Serialized tokens',ylabel='Examples');ax[0].legend()
ax[1].barh([k.split('/')[-1] for k in source],list(source.values()),color='#157d8b');ax[1].set(title='Actual training composition',xlabel='Examples');save(fig,'dataset')
logs=read_jsonl(G/'evidence/training_log.jsonl');latest={x['global_step']:x for x in logs if 'loss' in x and 'learning_rate' in x};steps=sorted(latest)
fig,ax=plt.subplots(1,2,figsize=(11,3.7),constrained_layout=True)
ax[0].plot(steps,[latest[s]['loss'] for s in steps],lw=.65,color='#157d8b');ax[0].set(title='Recorded weighted training objective',xlabel='Optimizer update',ylabel='Weighted loss')
ax[1].plot([1,2],[read_json(G/'evidence'/f'epoch_{e}.json')['validation_loss'] for e in [1,2]],marker='o',color='#b45c40');ax[1].set(title='Joint validation NLL',xlabel='Completed epoch',ylabel='Assistant-token NLL',xticks=[1,2]);save(fig,'training')
comparison=read_json(G/'evaluation/development_comparison.json')['summary']
fig,ax=plt.subplots(1,3,figsize=(12,3.7),constrained_layout=True)
for a,field,title in zip(ax,['correct','explanation_correct','raw_format_ok'],['Final answers','Explanations','Raw Helpy format']):
 rows=[next(x for x in comparison if x['model']==model and x['condition']=='helpy') for model in ['Baseline','Epoch1','Epoch2']]
 a.bar(['Base','Epoch 1','Epoch 2'],[x[field]/40 for x in rows],color=['#808b94','#53a4ac','#157d8b']);a.set(ylim=(0,1.05),title=title,ylabel='Fraction of 40 development cases')
save(fig,'model_comparison')
part3=read_json(G/'evaluation/part3/scored_results.json');rows=part3['results'];s=part3['summary']
fig,ax=plt.subplots(1,2,figsize=(11,3.7),constrained_layout=True)
keys=['easy','hard','adversarial'];ax[0].bar(keys,[s['accuracy_by_difficulty'][k] for k in keys],color='#157d8b');ax[0].set(ylim=(0,1.05),title='Reviewed agent answer accuracy',ylabel='Correct fraction')
ax[1].bar([x['id'] for x in rows],[x['latency_s'] for x in rows],color=['#b45c40' if x['operational_failure'] else '#157d8b' for x in rows]);ax[1].set(title='Actual latency; failures included',ylabel='Seconds');ax[1].tick_params(axis='x',rotation=60);save(fig,'agent_evaluation')
# Per-question CSV enables editing and recalculation without relying on figures.
with (G/'evaluation/part3/results.csv').open('w',encoding='utf-8',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
base=read_json(G/'evaluation/part4_baseline/scored_results.json');revised=read_json(G/'evaluation/part4/scored_results.json')
fig,ax=plt.subplots(1,3,figsize=(11,3.7),constrained_layout=True)
for a,key,title in zip(ax,['accuracy','mean_composite','mean_latency_s'],['Answer accuracy','Mean composite','Mean response latency (s)']):
 a.bar(['Baseline','Revision'],[base['summary'][key],revised['summary'][key]],color=['#157d8b','#b45c40']);a.set(title=title)
save(fig,'innovation')
summary={'part2':read_json(G/'evaluation/part2/scored_results.json')['summary'],'part3':s,'part4_baseline':base['summary'],'part4':revised['summary']}
for name in summary:
 data=read_json(G/'evaluation'/name/'scored_results.json');summary[name]['workflow_correct']=sum(x['workflow_ok'] for x in data['results'])
summary['part4']['successful_editor_executions']=sum(x['status']=='model_revision' for x in read_jsonl(G/'evaluation/part4/records.jsonl'))
summary['limitations']=['AI-assisted semantic review, not independent human certification','Small authored/development samples; no population generalization guarantee','Application format includes error fallbacks and does not measure learned raw-format compliance','Four Part 3 generation failures retained; one editor failure retains a valid baseline','Original minimum-loss checkpoint selected; extra retention acceptance failed','LFM Open License is custom and assessment open-source eligibility is unresolved']
atomic_json(G/'evaluation/final_results.json',summary)
print('Five editable SVG/PNG figures and final evidence-derived summary saved.')
