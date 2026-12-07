"""Optional untrusted-code checks inside an existing digest-pinned Docker image.

Never execute dataset/model Python on the notebook host. No image pull, host
mounts, network access, privileged container or shared Python state is allowed.
"""
from pathlib import Path
import json,platform,subprocess,tempfile,uuid
from ..common import require

def validate_python(code,tests,config):
    require(config.get('enabled') is True,'Code execution is disabled; explicit sandbox configuration required.')
    if config.get('backend')=='wasi':
        from .wasi_validation import validate
        from ..common import digest,atomic_json,read_json,file_hash
        root=Path(__file__).resolve().parents[2]
        identity=digest({'code':code,'tests':tests,'config':config,'backend_source':file_hash(Path(__file__).with_name('wasi_validation.py')),'runtime_manifest':file_hash(root/'outputs/tools/python_wasi/manifest.json')})
        cache=root/'outputs/cache/code_validation'/f'{identity}.json'
        if cache.exists():
            saved=read_json(cache);require(saved['sha256']==digest(saved['result']),'Cached code evidence corrupt.')
            return dict(saved['result'],cache_reused=True)
        result=validate(code,tests,config,root)
        atomic_json(cache,{'identity':identity,'result':result,'sha256':digest(result)})
        return result
    image=config['image'];require('@sha256:' in image and len(image.split('@sha256:')[1])==64,'Use a reviewed image pinned by full digest.')
    require(platform.system()=='Linux','Prepared code sandbox requires Linux; do not fall back to host execution.')
    require(len(code)+sum(map(len,tests))<100000,'Code-validation input too large.')
    name='helpy-v2-check-'+uuid.uuid4().hex
    command=['docker','run','--name',name,'--rm','--pull=never','--network=none','--read-only','--cap-drop=ALL','--security-opt=no-new-privileges','--pids-limit=32','--memory=256m','--cpus=1','--user=65534:65534','--tmpfs=/tmp:rw,noexec,nosuid,size=16m','-i',image,'python','-I','-B','-']
    payload='import resource\nresource.setrlimit(resource.RLIMIT_CPU,(3,3))\n'+code+'\n'+ '\n'.join(tests)
    directory=Path(__file__).resolve().parents[2]/'outputs/tmp';directory.mkdir(parents=True,exist_ok=True)
    def limit_output_file():
        import resource
        resource.setrlimit(resource.RLIMIT_FSIZE,(1024*1024,1024*1024))
    try:
        with tempfile.TemporaryFile(dir=directory) as out,tempfile.TemporaryFile(dir=directory) as err:
            result=subprocess.run(command,input=payload.encode(),stdout=out,stderr=err,timeout=config['timeout_seconds'],preexec_fn=limit_output_file)
            out.seek(0);err.seek(0)
            return {'passed':result.returncode==0 and bool(tests),'returncode':result.returncode,'stdout':out.read(2000).decode(errors='replace'),'stderr':err.read(2000).decode(errors='replace'),'sandbox_image':image,'tests':len(tests),'limitation':'Passing supplied tests does not prove full program correctness.'}
    except subprocess.TimeoutExpired:return {'passed':False,'error':'sandbox timeout','sandbox_image':image}
    finally:
        # Remove ONLY the uniquely named container created by this invocation.
        subprocess.run(['docker','rm','-f',name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=10)
