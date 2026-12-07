"""Pinned upstream assets, explicit trust review, immutable base and fresh adapters."""
from pathlib import Path
import ast,json,re
from ..common import atomic_json,check_receipt,configure_cache,digest,file_hash,read_json,receipt,require

def review_model_metadata(root,cfg):
    # Deliberately online only when DOWNLOAD_MODEL is manually enabled.
    configure_cache(root)
    from huggingface_hub import HfApi,hf_hub_download
    info=HfApi().model_info(cfg['model']['id'],revision=cfg['model']['revision'])
    require(info.sha==cfg['model']['revision'],'Requested model must be pinned to a full immutable commit.')
    folder=Path(root)/'models/base/source_review';folder.mkdir(parents=True,exist_ok=True)
    paths={}
    allowed=['README.md','LICENSE','config.json','tokenizer_config.json','chat_template.jinja']
    allowed += [s.rfilename for s in info.siblings if s.rfilename.endswith('.py')]
    for name in allowed:
        if name not in {s.rfilename for s in info.siblings}:continue
        require('/' not in name and '\\' not in name,'Unexpected remote-code path.')
        downloaded=hf_hub_download(cfg['model']['id'],name,revision=info.sha,cache_dir=str(Path(root)/'models/cache/huggingface/hub'))
        target=folder/name;raw=Path(downloaded).read_bytes()
        if target.exists():require(target.read_bytes()==raw,'Immutable source review file changed.')
        else:target.write_bytes(raw)
        if name.endswith('.py'):ast.parse(raw.decode('utf-8'))
        paths[name]=file_hash(target)
    report={'repo':cfg['model']['id'],'revision':info.sha,'files':paths,'custom_code_reviewed':False,'licensing_eligibility':'custom LFM license; not certified Elice-eligible','note':'Static syntax is not a security review. Review local source and create the signed-off approval JSON before weight download/custom code execution.'}
    atomic_json(folder/'manifest.json',report);return report

def download_model(root,cfg):
    configure_cache(root)
    check_receipt(root,'environment')
    from huggingface_hub import snapshot_download
    configure_cache(root);folder=Path(root)/'models/base/source_review'
    if not (folder/'manifest.json').exists():review_model_metadata(root,cfg)
    # Downloading inert pinned files is separate from importing custom Python.
    # The user's explicit execution of this cell authorizes the download; no
    # hand-authored approval JSON is required to acquire the public checkpoint.
    review=read_json(folder/'manifest.json')
    require(review['repo']==cfg['model']['id'],'Source manifest belongs to a different model.')
    require(review['revision']==cfg['model']['revision'],'Stale model source review.')
    for name,h in review['files'].items():require(file_hash(folder/name)==h,'Source review integrity failure.')
    snapshot=snapshot_download(cfg['model']['id'],revision=cfg['model']['revision'],cache_dir=str(Path(root)/'models/cache/huggingface/hub'),ignore_patterns=['*.gguf','*.onnx','*.bin'])
    p=Path(snapshot);files={str(f.relative_to(p)):file_hash(f) for f in p.rglob('*') if f.is_file()}
    require(all(files.get(name)==h for name,h in review['files'].items()),'Downloaded upstream source differs from the reviewed source manifest.')
    require(any(x.endswith('.safetensors') for x in files),'No safetensors base weights found.')
    atomic_json(Path(root)/'models/base/manifest.json',{'repo':cfg['model']['id'],'revision':cfg['model']['revision'],'cache_relative_path':str(p.resolve().relative_to(Path(root).resolve())),'files':files,'source_review_manifest_sha256':file_hash(folder/'manifest.json')})
    return receipt(root,'model_download','passed',{'next_action':'Review tokenizer template and model architecture; no model has been instantiated by download.'},binding=digest(cfg['model']),artifacts=[Path(root)/'models/base/manifest.json'])

def base_path(root,cfg):
    check_receipt(root,'model_download',digest(cfg['model']));m=read_json(Path(root)/'models/base/manifest.json');path=Path(root)/m['cache_relative_path']
    for name,h in m['files'].items():require((path/name).is_file() and file_hash(path/name)==h,'Base model cache changed: '+name)
    return path

def load_tokenizer(root,cfg):
    configure_cache(root)
    from transformers import AutoTokenizer
    path=base_path(root,cfg);tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True,trust_remote_code=False)
    require(tok.eos_token_id is not None and tok.chat_template,'Native EOS and chat template required.')
    require(tok.pad_token_id is not None,'Review a pad-token choice explicitly; do not silently alter tokenizer.')
    return tok

def load_base(root,cfg):
    configure_cache(root)
    import sys,importlib.metadata
    require(sys.version_info[:2]==(3,12) and sys.prefix!=sys.base_prefix,'Use the verified isolated V2 Python 3.12 kernel, not the bootstrap/shared interpreter.')
    environment=read_json(Path(root)/'outputs/environment/runtime_manifest.json')
    for name,version in environment['packages'].items():require(importlib.metadata.version(name)==version,'Current kernel dependency differs from verified manifest: '+name)
    import torch
    from transformers import AutoModelForCausalLM
    from ..monitoring.resources import assert_training_hardware
    check_receipt(root,'environment');assert_training_hardware(cfg,root);configure_cache(root)
    model=AutoModelForCausalLM.from_pretrained(str(base_path(root,cfg)),local_files_only=True,trust_remote_code=True,dtype=torch.bfloat16,attn_implementation='eager').to('cuda')
    model.eval()
    for p in model.parameters():p.requires_grad_(False)
    architecture={'parameter_count':sum(p.numel() for p in model.parameters()),'linear_modules':[{'name':n,'shape':list(m.weight.shape)} for n,m in model.named_modules() if isinstance(m,torch.nn.Linear)],'class':type(model).__name__,'base_revision':cfg['model']['revision']}
    atomic_json(Path(root)/'reports/model_architecture.json',architecture)
    return model

def fresh_adapter(model,cfg,root):
    from peft import LoraConfig,get_peft_model
    names=cfg['lora']['target_modules'];require(names and all(isinstance(x,str) for x in names),'Choose architecture-reviewed projection names; all-linear targeting is not automatic.')
    approval=read_json(Path(root)/'configs/architecture_approval.json')
    require(approval.get('approved') is True and approval.get('target_modules')==names and approval.get('architecture_sha256')==file_hash(Path(root)/'reports/model_architecture.json'),'Approve exact target modules against the observed architecture.')
    require(not hasattr(model,'peft_config'),'Never continue a smoke or pilot adapter into assessed training.')
    model=get_peft_model(model,LoraConfig(r=cfg['lora']['r'],lora_alpha=cfg['lora']['alpha'],lora_dropout=cfg['lora']['dropout'],target_modules=names,task_type='CAUSAL_LM',bias='none'))
    require(all('lora_' in n for n,p in model.named_parameters() if p.requires_grad),'Unexpected trainable base parameters.')
    require(any(p.requires_grad for p in model.parameters()),'No trainable adapter parameters.')
    model.config.use_cache=False
    if cfg['training']['gradient_checkpointing']:
        model.enable_input_require_grads();model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    return model
