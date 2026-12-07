"""One updating notebook display, persistent JSONL logs, no per-step output spam."""
from pathlib import Path
import html,json,math,time,uuid
from .resources import resources

class Dashboard:
    def __init__(self,root,run_id,torch):
        self.path=Path(root)/'logs'/f'{run_id}.jsonl';self.path.parent.mkdir(parents=True,exist_ok=True)
        self.torch=torch;self.handle=None;self.last_display=0;self.run_id=run_id;self.attempt_id=uuid.uuid4().hex
    def append(self,row):
        row=dict(row,run_id=self.run_id,attempt_id=self.attempt_id,event_id=uuid.uuid4().hex)
        with self.path.open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
        if time.monotonic()-self.last_display<2:return
        self.last_display=time.monotonic()
        from IPython.display import HTML,display
        keys=['epoch','global_step','planned_steps','progress_percent','samples_processed','tokens_processed','elapsed_s','eta_s','loss','moving_loss','adaptation_loss','replay_loss','kl_loss','gradient_norm','learning_rate','samples_per_s','tokens_per_s','latest_checkpoint','latest_recoverable_step','checkpoint_timestamp','resume_status','estimated_checkpoint_bytes','latest_retention']
        table='<table>'+''.join(f'<tr><th style="text-align:left">{html.escape(k)}</th><td>{html.escape(str(row[k]))}</td></tr>' for k in keys if k in row)+'</table>'
        table+='<details><summary>Measured resources</summary><pre>'+html.escape(json.dumps(row.get('resources',{}),indent=2))+'</pre></details>'
        if self.handle is None:self.handle=display(HTML(table),display_id=True)
        else:self.handle.update(HTML(table))

def plot_run(log_path,output):
    import matplotlib.pyplot as plt
    rows=[json.loads(x) for x in Path(log_path).read_text().split('\n') if x.strip()]
    rows=[x for x in rows if 'global_step' in x and 'loss' in x]
    # Raw attempts remain immutable. Charts materialize one latest record per
    # step, avoiding double-counting updates replayed after an unsaved crash.
    bystep={}
    for row in rows:
        if 'validation_loss' in row:
            if row['global_step'] in bystep:bystep[row['global_step']]['validation_loss']=row['validation_loss']
        elif 'learning_rate' in row:
            old=bystep.get(row['global_step'],{});bystep[row['global_step']]=dict(old,**row)
    rows=[bystep[k] for k in sorted(bystep)]
    if not rows:return None
    fig,axes=plt.subplots(2,3,figsize=(14,7),constrained_layout=True)
    plots=[('loss','Training loss'),('learning_rate','Learning rate'),('tokens_per_s','Measured tokens/second'),('gradient_norm','Gradient norm'),('gpu_allocated_bytes','Allocated GPU bytes'),('validation_loss','Validation loss')]
    for ax,(key,title) in zip(axes.flat,plots):
        pts=[(r['global_step'],r.get(key,r.get('resources',{}).get(key))) for r in rows];pts=[(x,y) for x,y in pts if y is not None]
        if pts:ax.plot(*zip(*pts))
        else:ax.text(.5,.5,'Not measured in these records',ha='center',transform=ax.transAxes)
        ax.set(title=title,xlabel='Committed optimizer step')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(output,dpi=140);return fig
