from pathlib import Path
from collections import Counter
from ..common import atomic_json,digest,file_hash,read_json,read_jsonl,receipt,require
from ..data.quality import normalize,number_template

def freeze_protocol(root,cfg):
    p=Path(root)/cfg['evaluation']['protocol'];protocol=read_json(p)
    require(protocol.get('approved') is True and protocol.get('reviewer'),'Approve quantitative margins/sample sizes before any adaptation.')
    sets={k:read_jsonl(Path(root)/cfg['evaluation'][k]) for k in ['development_suite','final_suite']}
    for key,rows in sets.items():
        require(len({r['id'] for r in rows})==len(rows),'Duplicate evaluation IDs.')
        require(all(r.get('query') and r.get('reference') and r.get('category') and r.get('scoring_notes') for r in rows),'Missing evaluation references/rubric.')
        minimum=protocol['minimum_development_cases'] if key=='development_suite' else protocol['minimum_final_cases']
        require(len(rows)>=minimum,'Evaluation suite is smaller than predeclared minimum: '+key)
        require(all(Counter(r['category'] for r in rows)[c]>=protocol['minimum_per_category'][key] for c in protocol['categories']),'Insufficient category representation.')
    require(not ({number_template(r['query']) for r in sets['development_suite']}&{number_template(r['query']) for r in sets['final_suite']}),'Development/final template overlap.')
    record={'protocol':protocol,'suite_sha256':{k:file_hash(Path(root)/cfg['evaluation'][k]) for k in sets},'generation':cfg['generation'],'tokenization':cfg['tokenization'],'model':cfg['model'],'notice':'AI-assisted review is not independent human evaluation; known public-model pretraining overlap cannot be excluded.'}
    dest=Path(root)/'data/test/frozen_protocol.json'
    if dest.exists():require(read_json(dest)==record,'Protocol already frozen differently; create a new study version, do not retune against old held-out cases.')
    else:atomic_json(dest,record)
    return receipt(root,'protocol_freeze','passed',{'development':len(sets['development_suite']),'final':len(sets['final_suite'])},binding=digest(record),artifacts=[dest]+[Path(root)/cfg['evaluation'][k] for k in sets])

def verify_protocol(root,cfg):
    from ..common import check_receipt
    check_receipt(root,'protocol_freeze');frozen=read_json(Path(root)/'data/test/frozen_protocol.json')
    require(frozen['generation']==cfg['generation'] and frozen['tokenization']==cfg['tokenization'],'Generation or prompt condition differs from the frozen protocol.')
    for key,h in frozen['suite_sha256'].items():require(file_hash(Path(root)/cfg['evaluation'][key])==h,'Frozen evaluation suite changed.')
    return frozen
