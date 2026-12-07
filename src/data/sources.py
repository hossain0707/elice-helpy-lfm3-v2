"""Only explicitly enabled, revision-pinned and reviewed training splits are acquired."""
from pathlib import Path
import hashlib,itertools,json,os,shutil
from ..common import atomic_json,check_receipt,configure_cache,digest,file_hash,read_json,receipt,require,save_jsonl

def candidate_table(root):
    catalog=read_json(Path(root)/'configs/datasets.json')
    return [{'name':s['id'],'url':'https://huggingface.co/datasets/'+s['id'],'revision':s['revision'],'category':s['category'],'enabled':s['enabled'],'selection_status':s['decision'],'adapter':s['adapter']} for s in catalog['sources']]

def download_datasets(root,cfg):
    configure_cache(root)
    check_receipt(root,'environment')
    from datasets import load_dataset
    configure_cache(root);catalog=read_json(Path(root)/'configs/datasets.json');selected=[s for s in catalog['sources'] if s['enabled']]
    require(selected,'No approved source selected. Research cards and actual records before enabling sources.')
    approvals=read_json(Path(root)/'configs/source_approvals.json');reports=[]
    for source in selected:
        approval=approvals.get(source['id'],{})
        require(len(source['revision'])==40 and approval.get('revision')==source['revision'],'Every dataset requires an immutable reviewed revision.')
        require(approval.get('training_permitted') is True and approval.get('reviewer') and approval.get('license_evidence_url'),'Missing source rights/provenance review for '+source['id'])
        require(source['split'] in approval.get('permitted_training_splits',[]) and 'test' not in source['split'].casefold(),'Only explicitly approved non-test source splits may enter training.')
        folder=Path(root)/'data/raw'/source['key'];folder.mkdir(parents=True,exist_ok=True)
        binding=digest({'source':source,'approval':approval});path=folder/'records.jsonl';meta=folder/'manifest.json'
        if meta.exists():
            m=read_json(meta);require(m['binding']==binding and file_hash(path)==m['sha256'],'Raw source changed; use a new source key, do not overwrite.');reports.append(m);continue
        if path.exists():
            progress=read_json(folder/'download_progress.json')
            require(progress['binding']==binding and path.stat().st_size==progress['bytes'] and file_hash(path)==progress['prefix_sha256'],'Raw finalization was interrupted or conflicts with existing data; inspect before recovery.')
            m={'source':source,'approval':approval,'binding':binding,'original_split_size':None,'downloaded_records':progress['records'],'sha256':file_hash(path),'note':'Recovered completed raw file after an interrupted manifest commit; original split size remains unknown.'};atomic_json(meta,m);reports.append(m);continue
        # Do not materialize millions of rows merely to select 15k examples.
        limit=source.get('max_raw_records');require(isinstance(limit,int) and limit>0,'Set an explicit bounded raw-example acquisition budget.')
        if source['id']=='allenai/math_qa':
            # Modern datasets does not execute legacy dataset scripts. Use the
            # official archive referenced by the exact reviewed script revision.
            import urllib.request,zipfile,io
            archive=folder/'MathQA.zip';origin='https://math-qa.github.io/math-QA/data/MathQA.zip'
            if not archive.exists():
                with urllib.request.urlopen(origin,timeout=90) as response:payload=response.read(32*1024*1024+1)
                require(len(payload)<=32*1024*1024,'MathQA archive exceeds acquisition bound.')
                partial=folder/'MathQA.zip.partial';partial.write_bytes(payload);partial.replace(archive)
            with zipfile.ZipFile(archive) as z:
                members=[i for i in z.infolist() if i.filename.split('/')[-1]=='train.json']
                require(len(members)==1 and members[0].file_size<=100*1024*1024,'Unexpected MathQA train archive layout/size.')
                records=json.loads(z.read(members[0]))
            from datasets import Dataset
            dataset=Dataset.from_list(records).to_iterable_dataset()
            atomic_json(folder/'upstream_archive.json',{'url':origin,'sha256':file_hash(archive),'script_revision':source['revision'],'limitation':'Original upstream archive URL is mutable; acquired bytes are pinned by this checksum, not by the HF script revision.'})
        else:
            dataset=load_dataset(source['id'],source.get('configuration'),split=source['split'],revision=source['revision'],cache_dir=str(Path(root)/'data/cache'),streaming=True)
        split_info=(getattr(dataset.info,'splits',None) or {}).get(source['split']);original_size=getattr(split_info,'num_examples',None)
        def attach_ordinal(row,index):
            require('_v2_source_ordinal' not in row,'Source has a reserved metadata field; choose an audited wrapper.')
            return {'_v2_source_ordinal':index}
        dataset=dataset.map(attach_ordinal,with_indices=True)
        if source.get('selection')=='stream_buffer_shuffle':dataset=dataset.shuffle(seed=cfg['seed'],buffer_size=min(10000,limit))
        else:require(source.get('selection')=='head','Unknown stream selection method; no hidden sampling substitution.')
        temp=folder/'records.partial.jsonl';progress=folder/'download_progress.json';n=0;hasher=hashlib.sha256()
        if temp.exists():
            require(progress.exists(),'Uncommitted raw partial exists; inspect it before explicitly starting a new source acquisition.')
            previous=read_json(progress);require(previous['binding']==binding,'Source acquisition configuration changed mid-download.')
            prefix=temp.read_bytes()[:previous['bytes']];require(hashlib.sha256(prefix).hexdigest()==previous['prefix_sha256'],'Partial raw download integrity failure.')
            with temp.open('r+b') as f:f.truncate(previous['bytes'])
            hasher.update(prefix);n=previous['records']
        with temp.open('ab') as out:
            if not progress.exists():atomic_json(progress,{'binding':binding,'records':0,'bytes':0,'prefix_sha256':hasher.hexdigest()})
            # Recreate the deterministic bounded stream and skip its committed prefix.
            # Cache reuse is backend-dependent; no exact network-resume claim is made.
            for row in itertools.islice(iter(dataset),n,limit):
                row=dict(row);ordinal=row.pop('_v2_source_ordinal');raw=(json.dumps({'source_id':n,'stream_map_index':int(ordinal),'record':row},ensure_ascii=False)+'\n').encode();out.write(raw);hasher.update(raw);n+=1
                if n%500==0:
                    out.flush();os.fsync(out.fileno());atomic_json(progress,{'binding':binding,'records':n,'bytes':out.tell(),'prefix_sha256':hasher.hexdigest()})
                    require(shutil.disk_usage(folder).free>=cfg['resources']['minimum_free_disk_gib']*2**30,'Raw acquisition stopped at a committed prefix because free storage fell below the configured reserve.')
            out.flush();os.fsync(out.fileno());atomic_json(progress,{'binding':binding,'records':n,'bytes':out.tell(),'prefix_sha256':hasher.hexdigest()})
        temp.replace(path)
        m={'source':source,'approval':approval,'binding':binding,'original_split_size':original_size,'size_provenance':'source metadata if available; unknown is not replaced with a guess','downloaded_records':n,'sha256':file_hash(path),'sampling':'bounded seeded buffer shuffle, not uniform sampling over an entire unseen dataset' if source.get('selection')=='stream_buffer_shuffle' else 'bounded head','id_provenance':'source_id is the deterministic selected-stream position; stream_map_index is library-scoped and not a global source ordinal','raw_preservation':'All selected source fields retained verbatim in JSON records; source parquet bytes are not claimed bundled.'}
        atomic_json(meta,m);reports.append(m)
    report=Path(root)/'reports/downloaded_sources.json';atomic_json(report,reports)
    return receipt(root,'dataset_download','passed',{'sources':len(reports),'raw_records':sum(x['downloaded_records'] for x in reports),'next_action':'Run conservative QA and inspect source-audit packets.'},binding=digest(catalog),artifacts=[report]+[Path(root)/'data/raw'/s['key']/'manifest.json' for s in selected])
