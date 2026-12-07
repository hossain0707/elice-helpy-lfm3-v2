"""Verified public adapter loading. No inference, download or training at import time."""
from pathlib import Path
import hashlib,json,os,statistics
from ..common import read_json,read_jsonl,file_hash,require,digest

BASE='LiquidAI/LFM3-1.7B'
BASE_REVISION='f382538cba9c99c6706a608e91c567c7b530b751'

def configuration(root):return read_json(Path(root)/'configs/release.json')

def choose_device(override='auto'):
    import torch,psutil
    require(override in ['auto','cuda','cpu'],'Device must be auto, cuda or cpu')
    cuda=torch.cuda.is_available() and override!='cpu'
    require(override!='cuda' or cuda,'Requested CUDA is unavailable; no silent substitution')
    if cuda:
        free,total=torch.cuda.mem_get_info();require(free>=6*2**30,'At least 6 GiB free GPU memory recommended for model restoration; free other models first')
        return 'cuda',torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    require(psutil.virtual_memory().available>=12*2**30,'CPU restoration requires at least 12 GiB available RAM')
    return 'cpu',torch.float32

def verify_adapter(folder,expected):
    folder=Path(folder)
    for name,h in expected['published_files'].items():
        require(Path(name).name==name,'Invalid adapter filename')
        require((folder/name).is_file() and file_hash(folder/name)==h,'Missing/corrupt selected adapter file: '+name)
    cfg=read_json(folder/'adapter_config.json')
    require(cfg['base_model_name_or_path']==BASE and cfg['revision']==BASE_REVISION,'Adapter base identity differs')
    require(cfg['r']==4 and cfg['lora_alpha']==8 and set(cfg['target_modules'])=={'q_proj','v_proj'},'Unexpected LoRA configuration')
    return cfg

def acquire_adapter(root):
    root=Path(root);release=configuration(root);expected=read_json(root/'evidence/model_integrity_manifest.json')
    local=Path(os.environ['HELPY_ADAPTER_PATH']) if os.environ.get('HELPY_ADAPTER_PATH') else root.parent/'huggingface'
    if local.is_dir():
        verify_adapter(local,expected);return local
    from huggingface_hub import snapshot_download
    folder=Path(snapshot_download(release['hf_repo'],revision=release['hf_artifact_revision'],allow_patterns=list(expected['published_files'])+['LICENSE','integrity_manifest.json'],cache_dir=str(root/'.cache/huggingface/hub'),token=False))
    verify_adapter(folder,expected);return folder

def load_selected(root,device='auto'):
    root=Path(root);folder=acquire_adapter(root)
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import PeftModel
    selected,dtype=choose_device(device)
    # Find only an already-pinned base cache in this checkout or its V2 parent, if present.
    base=None
    for parent in [root,root.parent,root.parent.parent]:
        candidate=parent/'models/cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots'/BASE_REVISION
        if candidate.is_dir():base=candidate;break
    if base is None:
        from huggingface_hub import snapshot_download
        base=Path(snapshot_download(BASE,revision=BASE_REVISION,cache_dir=str(root/'.cache/huggingface/hub'),ignore_patterns=['*.gguf','*.onnx','*.bin'],token=False))
    # Native model code must be reviewed; it is pinned to the exact official source revision.
    original=AutoModelForCausalLM.from_pretrained(str(base),local_files_only=True,trust_remote_code=True,dtype=dtype,attn_implementation='eager').to(selected)
    model=PeftModel.from_pretrained(original,str(folder),is_trainable=False).eval()
    tokenizer=AutoTokenizer.from_pretrained(str(folder),local_files_only=True,trust_remote_code=False)
    require(hashlib.sha256((folder/'chat_template.jinja').read_bytes()).hexdigest()==read_json(root/'evidence/model_integrity_manifest.json')['published_files']['chat_template.jinja'],'Template changed')
    return model,tokenizer,{'device':selected,'dtype':str(dtype),'checkpoint':'epoch 2 / update 1386','weights_sha256':file_hash(folder/'adapter_model.safetensors'),'notice':'Restoration is not an accuracy test; CPU and FP16 forward compatibility are not claimed verified by static checks.'}

def initialize_agent(model,tokenizer):
    import jsonschema
    from ..assessment.agent import HelpyAgent,make_model_generator
    from ..assessment.tools import execute_tool
    generator=make_model_generator(model,tokenizer)
    return HelpyAgent(generator,execute_tool,jsonschema.validate),generator

def recorded(root,name):
    folder=Path(root)/'evaluation'/name;records=read_jsonl(folder/'records.jsonl');reviews=read_json(folder/'semantic_reviews.json');protocol=read_json(folder/'protocol.json')
    require(reviews['records_sha256']==file_hash(folder/'records.jsonl'),'Saved review file binding differs')
    by_id={x['id']:x for x in reviews['judgments']}
    require(len(by_id)==len(records),'Incomplete published review')
    from ..assessment.workflow import bind_record
    for r in records:
        require(all(by_id[r['id']].get(k)==v for k,v in bind_record(r).items()),'Changed actual record or stale judgment')
        require(r['model_calls']<=6,'Six-call budget exceeded')
        for g in r['generations']:require(hashlib.sha256(g['raw'].encode()).hexdigest()==g['raw_sha256'],'Raw generation hash differs')
    return records,read_json(folder/'scored_results.json')

def display_records(root,name):
    from ..assessment.workflow import show_records
    print('VERIFIED RECORDED V2 EXPERIMENT — not new inference. AI-assisted, hash-bound semantic review.')
    records,scored=recorded(root,name);cases=read_json(Path(root)/'evaluation'/name/'protocol.json')['cases']
    show_records(records,cases)
    return records,scored

def display_scores(root,name):
    from ..evaluation.reporting import table
    records,data=recorded(root,name);summary=data['summary'];results=data['results']
    print('Recorded evaluation; semantic judgments are AI-assisted, not independent human certification.')
    print(json.dumps(summary,indent=2))
    table(results,['id','difficulty','correct','explanation_correct','format_ok','faithfulness','clarity','composite','latency_s','model_calls','operational_failure'])
    print('Workflow success:',sum(x['workflow_ok'] for x in results),'/',len(results),'; not a term in Elice composite')
    return results,summary

def plot_evaluation(root,name):
    import matplotlib.pyplot as plt
    _,data=recorded(root,name);summary=data['summary'];rows=data['results']
    fig,axes=plt.subplots(1,2,figsize=(11,3.6),constrained_layout=True)
    by=summary['accuracy_by_difficulty'];axes[0].bar(list(by),list(by.values()),color='#177f8f');axes[0].set_ylim(0,1.05);axes[0].set(title='Reviewed answer accuracy',ylabel='Correct fraction')
    axes[1].bar([r['id'] for r in rows],[r['latency_s'] for r in rows],color=['#ad553b' if r['operational_failure'] else '#177f8f' for r in rows]);axes[1].tick_params(axis='x',rotation=60);axes[1].set(title='Actual total latency; failures retained',ylabel='Seconds')
    from IPython.display import display,Image
    import io
    buffer=io.BytesIO();fig.savefig(buffer,format='png',dpi=140,bbox_inches='tight');display(Image(data=buffer.getvalue()));plt.close(fig);return fig

def training_charts(root):
    import matplotlib.pyplot as plt
    rows=read_jsonl(Path(root)/'evidence/training_log.jsonl');latest={r['global_step']:r for r in rows if 'learning_rate' in r and 'loss' in r};steps=sorted(latest)
    epochs=[read_json(Path(root)/'evidence'/f'epoch_{i}.json') for i in [1,2]]
    fig,axes=plt.subplots(1,2,figsize=(11,3.5),constrained_layout=True)
    axes[0].plot(steps,[latest[s]['loss'] for s in steps],linewidth=.7,color='#177f8f');axes[0].set(title='Recorded training objective',xlabel='Optimizer update',ylabel='Weighted CE + replay KL')
    axes[1].plot([1,2],[e['validation_loss'] for e in epochs],marker='o',color='#ad553b');axes[1].set(title='Joint validation loss',xlabel='Completed epoch',ylabel='Assistant-token NLL',xticks=[1,2]);from IPython.display import display,Image
    import io
    buffer=io.BytesIO();fig.savefig(buffer,format='png',dpi=140,bbox_inches='tight');display(Image(data=buffer.getvalue()));plt.close(fig);return fig

def data_charts(root):
    import matplotlib.pyplot as plt
    d=read_json(Path(root)/'evidence/token_lengths.json');sources=read_json(Path(root)/'evidence/dataset_resource_measurements.json')['train']['by_source']
    fig,axes=plt.subplots(1,2,figsize=(11,3.5),constrained_layout=True)
    for split in ['train','validation']:axes[0].hist(d[split]['lengths'],bins=24,alpha=.65,label=split)
    axes[0].axvline(512,color='#ad553b',ls='--');axes[0].set(title='Actual retained serialized lengths',xlabel='Tokens',ylabel='Records');axes[0].legend()
    axes[1].barh([x.split('/')[-1] for x in sources],list(sources.values()),color='#177f8f');axes[1].set(title='Actual training source composition',xlabel='Examples');from IPython.display import display,Image
    import io
    buffer=io.BytesIO();fig.savefig(buffer,format='png',dpi=140,bbox_inches='tight');display(Image(data=buffer.getvalue()));plt.close(fig);return fig
