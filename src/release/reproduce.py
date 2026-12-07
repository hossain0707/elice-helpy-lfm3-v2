"""Explicit staged reconstruction of the recorded method. Never runs on import."""
from pathlib import Path
import argparse,importlib.util,json,shutil,sys,tarfile,urllib.request
from ..common import atomic_json,read_json,require,file_hash,digest,check_receipt
ROOT=Path(__file__).resolve().parents[2]

def initialize(workspace):
    workspace=Path(workspace).resolve();require(workspace!=ROOT,'Use a new reproduction workspace, not the immutable release/evidence checkout')
    workspace.mkdir(parents=True,exist_ok=True)
    require(not any(workspace.iterdir()),'Initialize an empty workspace; never overwrite an existing experiment')
    for directory in ['src','configs','scripts']:
        source=ROOT/directory
        if source.exists():shutil.copytree(source,workspace/directory,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for source,target in [('research/development.jsonl','data/test/development.jsonl'),('research/heldout.jsonl','data/test/heldout.jsonl'),('research/data_quality_decisions.json','data/quality_decisions.json'),('research/source_audit_reviews.json','data/source_audit_reviews.json'),('research/near_pair_review.json','data/near_pair_review.json')]:
        destination=workspace/target;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/source,destination)
    atomic_json(workspace/'REPRODUCTION_WORKSPACE.json',{'original_release':str(ROOT.name),'notice':'Fresh acquisition, model inference and training require explicit action stages. New semantic outputs need new reviews; no scores copied.'})
    return {'workspace':str(workspace),'next':'cd into this workspace, then run each explicit stage in the documented order'}

def prepare_wasi(root):
    m=read_json(root/'configs/wasi_manifest.json');folder=root/'outputs/tools/python_wasi';folder.mkdir(parents=True,exist_ok=True)
    name=m['source'].rsplit('/',1)[-1];archive=folder/name
    if not archive.exists():
        with urllib.request.urlopen(m['source'],timeout=90) as response,archive.open('wb') as output:
            shutil.copyfileobj(response,output)
    require(file_hash(archive)==m['sha256'],'WASI archive changed; do not execute source programs')
    runtime=folder/'runtime';runtime.mkdir(exist_ok=True)
    with tarfile.open(archive) as tar:
        require(sum(x.size for x in tar.getmembers())<1024**3,'WASI extraction exceeds 1 GiB')
        for relative,expected in m['runtime_files'].items():
            destination=(runtime/relative).resolve();require(destination.is_relative_to(runtime.resolve()),'Unsafe WASI destination')
            destination.parent.mkdir(parents=True,exist_ok=True)
            matches=[x for x in tar.getmembers() if x.name==relative or x.name.endswith('/'+relative)]
            if not matches and expected==__import__('hashlib').sha256(b'').hexdigest() and relative.endswith('/.empty'):
                destination.write_bytes(b'');continue
            require(len(matches)==1 and matches[0].isfile(),'Expected one regular checksum-pinned WASI file: '+relative)
            with tar.extractfile(matches[0]) as source,destination.open('wb') as target:shutil.copyfileobj(source,target)
    for name,h in m['runtime_files'].items():require((runtime/name).exists() and file_hash(runtime/name)==h,'WASI extracted runtime checksum mismatch')
    atomic_json(folder/'manifest.json',m)
    return {'wasi':'verified','archive_sha256':m['sha256']}

def stage(name,authorize=False,accept_failed=False,reviewer=None):
    root=ROOT;require((root/'REPRODUCTION_WORKSPACE.json').exists(),'Initialize and cd into a fresh reproduction workspace first; original release evidence is read-only')
    cfg=read_json(root/'configs/training.json')
    if name=='environment':
        from ..monitoring.resources import verify_environment
        return verify_environment(root,cfg)
    if name=='acquire':
        from ..training.model import download_model
        from ..data.sources import download_datasets
        download_model(root,cfg);prepare_wasi(root);return download_datasets(root,cfg)
    if name=='clean':
        from ..data.quality import clean
        return clean(root,cfg)
    if name=='compose':
        from ..data.quality import compose
        return compose(root,cfg)
    if name=='preprocess':
        from ..data.tokenization import tokenize_split,freeze
        from ..evaluation.protocol import freeze_protocol
        tokenize_split(root,cfg);freeze_protocol(root,cfg);return freeze(root,cfg)
    if name=='baseline':
        from ..workflow import baseline
        return baseline(root,cfg)
    if name=='review-baseline':
        from ..workflow import review_baseline
        result=review_baseline(root,cfg)
        from ..common import read_jsonl
        rows=read_jsonl(root/'data/validation/encoded.jsonl')[:cfg['pilot']['validation_examples']]
        atomic_json(root/'reports/baseline_review_verification.json',{'pilot_validation_identity':{'ids_sha256':digest([r['id'] for r in rows]),'validation_file_sha256':file_hash(root/'data/validation/encoded.jsonl'),'loss_file_sha256':file_hash(root/'outputs/generations/baseline/pilot_validation_loss.json')},'notice':'Fresh review files were required by review_baseline; no historical semantic scores copied.'})
        return result
    if name in ['smoke','pilot-replay','pilot-kl','train','continue-epoch2']:
        require(authorize,'Optimizer/model experiments require the explicit --authorize-training flag; none are started by notebook opening or default execution')
    if name=='smoke':
        from ..training.smoke import smoke
        return smoke(root,cfg)
    if name in ['pilot-replay','pilot-kl']:
        from ..workflow import run_training
        return run_training(root,cfg,'pilot_replay' if name=='pilot-replay' else 'pilot_kl',True,'auto')
    if name=='train':
        if accept_failed:
            require(bool(reviewer),'--reviewer is required for an explicit acceptance-policy override')
            from ..training.pilot_design import suffix
            smoke='smoke'+suffix(cfg);check_receipt(root,'dataset_freeze');check_receipt(root,'baseline_review');check_receipt(root,smoke)
            paths=['outputs/stages/dataset_freeze.json','outputs/stages/baseline_review.json','outputs/stages/'+smoke+'.json']
            atomic_json(root/'configs/full_training_user_override.json',{'approved':True,'accept_failed_pilot':True,'authorized_by':'project owner','reviewer':reviewer,'user_instruction':'Explicit reproduction CLI --authorize-training --accept-failed-pilot; proceed without relabeling scientific gates','selected_mode':'pilot_kl','configuration_sha256':digest(cfg),'artifacts':{p:file_hash(root/p) for p in paths}})
        from ..workflow import run_training
        return run_training(root,cfg,'full',True,'auto')
    if name=='continue-epoch2':
        require(accept_failed and bool(reviewer),'Explicit --accept-failed-pilot and --reviewer required to defer review until the configured second epoch')
        from ..training.checkpoints import verify
        pointer=read_json(root/'outputs/runs/full_active.json');run=root/pointer['run'];latest=read_json(run/'latest.json');folder=run/latest['checkpoint'];verify(folder,pointer['identity'])
        atomic_json(root/'configs/complete_two_epochs_authorization.json',{'approved':True,'user_instruction':'Explicit reproduction CLI accepts completing the configured two epochs; semantic review is deferred, not passed','reviewer':reviewer,'configuration_sha256':digest(cfg),'run':pointer['run'],'checkpoint':folder.name,'checkpoint_manifest_sha256':file_hash(folder/'manifest.json')})
        spec=importlib.util.spec_from_file_location('authorized_epoch_boundary',root/'scripts/resume_authorized_epoch_two.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module.prepare(root)
    if name=='select':
        from ..assessment.workflow import selected_checkpoint
        return selected_checkpoint(root)[1]
    raise ValueError('Unknown reproduction stage: '+name)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',required=True,choices=['initialize','environment','acquire','clean','compose','preprocess','baseline','review-baseline','smoke','pilot-replay','pilot-kl','train','continue-epoch2','select']);p.add_argument('--workspace');p.add_argument('--authorize-training',action='store_true');p.add_argument('--accept-failed-pilot',action='store_true');p.add_argument('--reviewer')
    a=p.parse_args()
    if a.stage=='initialize' and not a.workspace:p.error('--workspace is required for initialization')
    result=initialize(a.workspace) if a.stage=='initialize' else stage(a.stage,a.authorize_training,a.accept_failed_pilot,a.reviewer)
    print(json.dumps(result,indent=2,default=str))
if __name__=='__main__':main()
