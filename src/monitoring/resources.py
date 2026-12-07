"""Hardware probes are explicit calls, never import side effects."""
import importlib.metadata, os, platform, shutil, subprocess, sys, time
from pathlib import Path
from ..common import atomic_json, configure_cache,receipt, require

def resources(torch=None,root=None):
    import psutil
    disk=shutil.disk_usage(Path(root) if root is not None else Path.cwd());process=psutil.Process();ram=psutil.virtual_memory()
    result={'cpu_percent':psutil.cpu_percent(interval=None),'process_rss_bytes':process.memory_info().rss,'ram_total_bytes':ram.total,'ram_available_bytes':ram.available,'disk_free_bytes':disk.free,'disk_total_bytes':disk.total}
    if torch is not None and torch.cuda.is_available():
        free,total=torch.cuda.mem_get_info();result.update(gpu_free_bytes=free,gpu_total_visible_bytes=total,gpu_allocated_bytes=torch.cuda.memory_allocated(),gpu_reserved_bytes=torch.cuda.memory_reserved(),gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated())
    if shutil.which('nvidia-smi'):
        r=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,utilization.gpu,temperature.gpu,power.draw,memory.total,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
        result['nvidia_smi']={'returncode':r.returncode,'rows':r.stdout.strip(),'scope':'physical GPU telemetry; utilization/temperature/power may be unavailable or shared under MIG, not assumed allocated-device metrics'}
    return result

def verify_environment(root,cfg):
    configure_cache(root)
    import torch, psutil
    if torch.cuda.is_available():torch.cuda.set_device(cfg['resources']['device_index'])
    packages={}
    for name in cfg['dependency_packages']:
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    import_errors={}
    import importlib as module_loader
    for module in ('numpy','pyarrow','datasets','transformers','peft','accelerate'):
        try:module_loader.import_module(module)
        except Exception as error:import_errors[module]=f'{type(error).__name__}: {error}'
    missing=[k for k,v in packages.items() if v is None]
    mismatches={k:{'expected':v,'actual':packages.get(k)} for k,v in cfg['expected_versions'].items() if (packages.get(k) or '').split('+')[0]!=v}
    gpu=[]
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p=torch.cuda.get_device_properties(i);gpu.append({'index':i,'name':p.name,'visible_bytes':p.total_memory,'sm_count':p.multi_processor_count,'compute_capability':[p.major,p.minor]})
    report={'python':sys.version,'platform':platform.platform(),'executable':sys.executable,'isolated':sys.prefix!=sys.base_prefix,'packages':packages,'missing_packages':missing,'import_errors':import_errors,'version_mismatches':mismatches,'torch_cuda_version':torch.version.cuda,'cuda_available':torch.cuda.is_available(),'bf16_supported':torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'fp16_hardware_candidate':bool(gpu and gpu[0]['compute_capability'][0]>=7),'fp16_model_runtime_verified':False,'accessible_cpus':len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count(),'gpus':gpu,'resources':resources(torch,root),'arithmetic_probe':None,'training_compatibility_verified':False}
    if report['cuda_available'] and report['bf16_supported']:
        a=torch.ones((16,16),device='cuda',dtype=torch.bfloat16);b=a@a;torch.cuda.synchronize()
        require(torch.isfinite(b).all().item() and b[0,0].item()==16,'GPU arithmetic failed.');del a,b
        report['arithmetic_probe']='BF16 16x16 matrix product passed; model compatibility still requires smoke test'
    path=Path(root)/'outputs/environment/runtime_manifest.json';atomic_json(path,report)
    lock=Path(root)/'configs/requirements.observed.lock';lock.write_text('\n'.join(sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions()))+'\n',encoding='utf-8')
    dependency_check=subprocess.run([sys.executable,'-m','pip','check'],capture_output=True,text=True,timeout=60)
    report['pip_check']={'returncode':dependency_check.returncode,'stdout':dependency_check.stdout,'stderr':dependency_check.stderr};atomic_json(path,report)
    passed=not import_errors and not missing and not mismatches and dependency_check.returncode==0 and report['isolated'] and sys.version_info[:2]==(3,12) and report['bf16_supported']
    return receipt(root,'environment','passed' if passed else 'blocked',{'manifest':str(path.relative_to(root)),'next_action':'Review manifest and smoke-test model compatibility; metadata alone is not certification.'},artifacts=[path,lock])

def assert_training_hardware(cfg,root=None):
    import torch
    require(torch.cuda.is_available(),'Training requires CUDA, never TPU/automatic CPU fallback.')
    require(0<=cfg['resources']['device_index']<torch.cuda.device_count(),'Requested CUDA device index is not visible to this process.')
    torch.cuda.set_device(cfg['resources']['device_index'])
    require(torch.cuda.is_bf16_supported(),'BF16 support required for the prepared training path.')
    free,total=torch.cuda.mem_get_info();require(free>=cfg['resources']['minimum_free_vram_gib']*2**30,'Insufficient actually free allocated-device VRAM.')
    require(shutil.disk_usage(root or '.').free>=cfg['resources']['minimum_free_disk_gib']*2**30,'Insufficient free workspace storage.')
