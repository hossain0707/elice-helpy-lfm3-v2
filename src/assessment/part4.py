"""Fresh bounded comparison for the reused Evidence Ledger Revision design."""
from pathlib import Path
import hashlib,json,os
from ..common import atomic_json,read_json,read_jsonl,require,digest,file_hash
from .innovation import revise_with_evidence
from .agent import format_helpy,format_ok
from .workflow import bind_record

def run_revisions(root,protocol,base_records,agent,generator):
    root=Path(root);folder=root/'outputs/assessment/part4';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'records.jsonl'
    identity=digest({'protocol':protocol,'baseline_records':[digest(r) for r in base_records],
        'source':file_hash(root/'src/assessment/innovation.py'),'generator_source':file_hash(root/'src/assessment/agent.py')})
    records=read_jsonl(path) if path.exists() else []
    require(len({r['id'] for r in records})==len(records),'Duplicate revision case')
    require(all(r['execution_identity']==identity for r in records),'Revision evidence is from a different implementation or baseline; preserve before a versioned rerun')
    for r in records:
        require(r.get('execution_record_sha256')==digest({k:v for k,v in r.items() if k!='execution_record_sha256'}),'Revision record integrity mismatch')
    done={r['id'] for r in records}
    for base in base_records:
        if base['id'] in done:continue
        out=revise_with_evidence(agent,base,generator,format_helpy,max_calls=6)
        require(out['total_model_calls']<=6,'Combined baseline+revision budget exceeded')
        record={**out,'id':base['id'],'execution_identity':identity,'protocol_sha256':protocol['protocol_sha256'],
            'model_calls':out['total_model_calls'],'latency_s':out['end_to_end_latency_s'],
            'failure':out.get('revision_error') or base.get('failure'),
            'generations':base['generations']+out['revision_generations'],
            'trace':base['trace']+[{'event':'EVIDENCE_LEDGER_REVISION','ledger':out['evidence_ledger'],'status':out['status']}],
            'format_ok':format_ok(out['answer'])}
        record['execution_record_sha256']=digest(record)
        with path.open('a',encoding='utf-8') as f:f.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
        records.append(record);print('Revision',base['id'],out['status'],'combined calls',record['model_calls'])
    require(len(records)==len(base_records),'Incomplete revision comparison')
    packet={'protocol_sha256':protocol['protocol_sha256'],'records_sha256':file_hash(path),'review_instructions':'Review against the same frozen references as part4_baseline. Score independently, preserve regressions. Disclose AI assistance.',
        'judgments':[{'id':r['id'],**bind_record(r),'correct':None,'explanation_correct':None,'faithfulness':None,'clarity':None,'abstained':None,'workflow_ok':None,'rationale':None} for r in records]}
    atomic_json(folder/'review_packet.json',packet)
    return records

def compare(before,after):
    old={r['id']:r for r in before};out=[]
    for new in after:
        a=old[new['id']];reviewed=a['semantic_review_complete'] and new['semantic_review_complete']
        out.append({'id':new['id'],'baseline_correct':a['correct'],'revised_correct':new['correct'],'baseline_composite':a['composite'],
            'revised_composite':new['composite'],'composite_delta':new['composite']-a['composite'] if reviewed else None,
            'baseline_latency_s':a['latency_s'],'revised_latency_s':new['latency_s'],'combined_calls':new['model_calls'],'semantic_review_complete':reviewed})
    return out
