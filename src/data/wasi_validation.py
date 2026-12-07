"""Capability-limited Python WASI runner; dataset code never executes in host Python.

Only the checksum-verified Python standard library is preopened read-only. No
project directory, credentials, network sockets, or host environment are exposed.
Each call has a fresh store, bounded memory/fuel and bounded captured output.
"""
from pathlib import Path
import hashlib,json,time
from ..common import read_json,file_hash,require

_runtime=None

def _load(root):
    global _runtime
    import wasmtime
    folder=Path(root)/'outputs/tools/python_wasi';manifest=read_json(folder/'manifest.json')
    archive=next(folder.glob('python-*-wasi-sdk-*.tar.gz'))
    require(file_hash(archive)==manifest['sha256'],'WASI distribution archive integrity failure.')
    runtime=folder/'runtime';files=manifest.get('runtime_files',{})
    require(files,'WASI runtime file manifest missing; verify extracted distribution first.')
    for name,h in files.items():require(file_hash(runtime/name)==h,'WASI runtime integrity failure: '+name)
    identity=(str(folder.resolve()),manifest['sha256'])
    if _runtime is None or _runtime[0]!=identity:
        config=wasmtime.Config();config.consume_fuel=True
        engine=wasmtime.Engine(config);module=wasmtime.Module.from_file(engine,str(runtime/'bin/python-3.12.0.wasm'))
        linker=wasmtime.Linker(engine);linker.define_wasi()
        _runtime=(identity,engine,module,linker,runtime)
    return _runtime[1:]

def validate(code,tests,config,root):
    import wasmtime
    require(len(code)+sum(map(len,tests))<100000,'Code-validation input too large.')
    engine,module,linker,runtime=_load(root);store=wasmtime.Store(engine)
    fuel=int(config.get('fuel',300_000_000));store.set_fuel(fuel);store.set_limits(memory_size=256*1024*1024,instances=1,memories=1)
    output={'stdout':bytearray(),'stderr':bytearray()};truncated={'stdout':False,'stderr':False}
    def capture(name):
        def write(data):
            room=max(0,4096-len(output[name]));output[name].extend(data[:room]);truncated[name]|=len(data)>room
            return len(data)
        return write
    wasi=wasmtime.WasiConfig();wasi.argv=['python','-I','-B','-c',code+'\n'+'\n'.join(tests)]
    wasi.env=[('PYTHONHASHSEED','0')]
    wasi.preopen_dir(str(runtime/'usr'),'/usr',wasmtime.DirPerms.READ_ONLY,wasmtime.FilePerms.READ_ONLY)
    wasi.stdout_custom=capture('stdout');wasi.stderr_custom=capture('stderr');store.set_wasi(wasi)
    start=time.perf_counter();exit_code=0;trap=None
    try:
        instance=linker.instantiate(store,module);instance.exports(store)['_start'](store)
    except wasmtime.ExitTrap as error:exit_code=error.code
    except (wasmtime.Trap,wasmtime.WasmtimeError) as error:exit_code=-1;trap=str(error)
    result={'passed':exit_code==0 and bool(tests),'returncode':exit_code,'stdout':output['stdout'].decode(errors='replace'),'stderr':output['stderr'].decode(errors='replace'),'trap':trap,'output_truncated':truncated,'tests':len(tests),'backend':'wasmtime-39.0.0 / checksum-pinned CPython-3.12.0 WASI','fuel_used':fuel-store.get_fuel(),'memory_limit_bytes':256*1024*1024,'elapsed_s':time.perf_counter()-start,'limitation':'Supplied-test success is not proof of full functional correctness. WASI Python is a separate compatibility backend, not native CUDA Python.'}
    store.close();return result
