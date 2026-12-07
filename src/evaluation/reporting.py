"""CPU reporting only when manually called; never substitutes for model execution."""
from pathlib import Path
import html,json
from ..common import read_json,read_jsonl,require

def table(rows,columns=None):
    from IPython.display import HTML,display
    if not rows:display(HTML('<p>No completed records. Pending execution.</p>'));return
    columns=columns or list(rows[0]);body='<table><thead><tr>'+''.join('<th>'+html.escape(str(c))+'</th>' for c in columns)+'</tr></thead><tbody>'
    for row in rows:body+='<tr>'+''.join('<td>'+html.escape(str(row.get(c,'')))+'</td>' for c in columns)+'</tr>'
    display(HTML(body+'</tbody></table>'))

def show_report(path):
    path=Path(path)
    if not path.exists():table([{'status':'Pending','artifact':str(path)}]);return None
    report=read_json(path)
    if isinstance(report,list):table(report)
    elif 'checks' in report:table(report['checks'],['test','expected','actual','status'])
    else:table([{'field':k,'value':v if not isinstance(v,(dict,list)) else f'{len(v)} structured entries; see saved report'} for k,v in report.items()])
    return report

def show_generations(path,count=3,only_validation=False):
    path=Path(path)
    if not path.exists():return None
    rows=read_jsonl(path)
    if only_validation:rows=[r for r in rows if r['id'].startswith('VAL:')]
    table([{'id':r['id'],'instruction':r['query'],'expected_answer':r.get('expected_final_answer',r['reference']),'generated_output':r['content'],'native_wire_text_location':str(path),'termination':r['termination_reason'],'latency_s':round(r['latency_s'],3)} for r in rows[:count]])

def show_final_metrics(path):
    path=Path(path)
    if not path.exists():return None
    report=read_json(path);rows=[]
    for pair in report['comparisons']:
        for label in ['baseline','candidate']:
            m=pair[label];rows.append({'condition':pair['condition'],'model':label,'n':m['n'],'correct':m['correct'],'explanation_correct':m['explanation_correct'],'raw_format_ok':m['raw_format_ok'],'faithfulness':round(m['faithfulness_mean'],3),'clarity':round(m['clarity_mean'],3),'mean_latency_s':round(m['mean_latency_s'],3),'p95_latency_s':round(m['p95_latency_s_nearest_rank'],3),'operational_failures':m['operational_failures']})
    table(rows)
    table([{'validation_metric':k,'value':v} for k,v in report['selected_validation_sample'].items()])
    table([{'full_validation_metric':k,'value':v} for k,v in report['perplexity'].items()])

def checkpoint_table(path):
    path=Path(path)
    if path.exists():table(read_json(path)['epochs'])

def plot_comparison(path,output):
    import matplotlib.pyplot as plt
    report=read_json(path);fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    for ax,key,title in zip(axes,['correct','explanation_correct','raw_format_ok'],['Answer correctness','Explanation correctness','Raw Helpy format']):
        labels=[];base=[];candidate=[]
        for pair in report['comparisons']:
            labels.append(pair['condition']);base.append(pair['baseline'][key]/pair['baseline']['n']);candidate.append(pair['candidate'][key]/pair['candidate']['n'])
        positions=list(range(len(labels)));ax.bar([i-.18 for i in positions],base,width=.36,label='original');ax.bar([i+.18 for i in positions],candidate,width=.36,label='selected');ax.set(xticks=positions,xticklabels=labels,ylim=(0,1.05),title=title,ylabel='Proportion');ax.legend()
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(output,dpi=140);return fig

def final_summary(root):
    root=Path(root);status=read_json(root/'progress.json')
    rows=[]
    for name in ['environment','model_download','dataset_download','cleaning','composition','tokenization','dataset_freeze','protocol_freeze','baseline_generation','baseline_review','smoke','pilot_gate','full_training','selection','final_generation','final_review','export']:
        p=root/'outputs/stages'/f'{name}.json';value=read_json(p)['status'] if p.exists() else 'not executed'
        rows.append({'stage':name,'status':('✓ verified stage receipt' if value=='passed' else value),'scope':'Receipt is not a blanket compatibility or capability guarantee.'})
    table(rows);return rows
