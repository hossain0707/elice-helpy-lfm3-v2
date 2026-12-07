"""Auditable lexical overlap and annotation checks; not universal semantic proof."""
from pathlib import Path
from collections import Counter,defaultdict
from decimal import Decimal
from fractions import Fraction
import ast,math,operator,random,re
from ..common import atomic_json,check_receipt,digest,file_hash,read_json,read_jsonl,receipt,require,save_jsonl

def normalize(text):return ' '.join(str(text).casefold().split())
def number_template(text):return re.sub(r'[-+]?\d+(?:[.,]\d+)*(?:/\d+)?','<number>',normalize(text))
def equivalent_answers(left,right):
    if normalize(left)==normalize(right):return True
    pattern=r'\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:/\d+)?)\s*([^\d]*)'
    a=re.fullmatch(pattern,left.replace(',',''));b=re.fullmatch(pattern,right.replace(',',''))
    if not a or not b or normalize(a[2])!=normalize(b[2]):return False
    try:return Fraction(a[1])==Fraction(b[1])
    except (ValueError,ZeroDivisionError):return False
def shingles(text):
    words=re.findall(r'\w+|[^\w\s]',number_template(text));n=4
    return {' '.join(words[i:i+n]) for i in range(max(1,len(words)-n+1))}

def arithmetic(expression):
    ops={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}
    def walk(node):
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):return Decimal(str(node.value))
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.USub,ast.UAdd)):return -walk(node.operand) if isinstance(node.op,ast.USub) else walk(node.operand)
        if isinstance(node,ast.BinOp) and type(node.op) in ops:return ops[type(node.op)](walk(node.left),walk(node.right))
        raise ValueError('Unsupported annotation syntax; requires review.')
    require(len(expression)<=160,'Annotation expression too long.')
    tree=ast.parse(expression.replace(',',''),mode='eval');require(len(list(ast.walk(tree)))<70,'Expression too complex.')
    return walk(tree.body)

def source_record(source,raw):
    row=raw['record'];adapter=source['adapter'];flags=[]
    if adapter=='gsm8k':
        question=row.get('question','').strip();answer=row.get('answer','')
        if answer.count('####')!=1:raise ValueError('Missing/ambiguous GSM answer delimiter.')
        reasoning,response=(x.strip() for x in answer.split('####'))
        for expression in re.findall(r'<<([^<>]+)>>',reasoning):
            try:
                lhs,rhs=expression.rsplit('=',1);actual=arithmetic(lhs);expected=arithmetic(rhs)
                if abs(actual-expected)>max(Decimal('0.000001'),abs(expected)*Decimal('0.000001')):flags.append('arithmetic_annotation_mismatch:'+expression)
            except Exception:flags.append('unsupported_annotation:'+expression)
        # Remove only calculator annotations; retain prose/equations and answer.
        reasoning=re.sub(r'<<[^<>]+>>','',reasoning)
        if '<<' in reasoning or '>>' in reasoning:flags.append('malformed_annotation_markup')
    elif adapter=='educational_qa' and source['id']=='allenai/math_qa':
        question=str(row.get('Problem','')).strip()
        options=str(row.get('options','')).strip()
        parsed={m[0].lower():m[1].strip(' ,') for m in re.findall(r'([a-e])\s*\)\s*(.*?)(?=\s*,?\s*[a-e]\s*\)|$)',options,re.S|re.I)}
        label=str(row.get('correct','')).strip().lower()
        require(label in parsed,'MathQA answer choice could not be resolved.')
        question+='\nOptions: '+options
        reasoning=str(row.get('Rationale','')).strip()
        response=label+') '+parsed[label]
    elif adapter=='numina':
        require(row.get('problem_is_valid')=='Yes','Numina source marks problem invalid/incomplete.')
        require(row.get('solution_is_valid')=='Yes','Numina source marks solution invalid/incomplete.')
        question=str(row.get('problem','')).strip();reasoning=str(row.get('solution','')).strip();response=str(row.get('answer') or '').strip()
        require(response.casefold() not in ['proof','notfound','nan','none',''],'Numina has no explicit verifiable final-answer target; proof-only records retained raw, excluded from numerical-answer SFT.')
    elif adapter=='openmath':
        question=str(row.get('problem','')).strip();reasoning=str(row.get('generated_solution','')).strip();response=str(row.get('expected_answer') or '').strip()
    elif adapter in {'openmath','numina','educational_qa'}:
        question=str(row.get(source.get('question_field','problem'),'')).strip()
        reasoning=str(row.get(source.get('reasoning_field','generated_solution'),'')).strip()
        response=str(row.get(source.get('response_field','expected_answer'),'')).strip()
    elif adapter=='arc_replay':
        question=row['question'];choices=row['choices'];labels=choices['label'];texts=choices['text'];label=str(row['answerKey']);require(label in labels,'Unresolvable source answer choice.')
        question+='\n'+'\n'.join(f'{a}. {b}' for a,b in zip(labels,texts));response=label+'. '+texts[labels.index(label)];reasoning=''
        messages=[{'role':'user','content':question},{'role':'assistant','content':response}]
        require(source.get('kind')=='replay','Answer-only ARC records are preservation data, not invented explanation SFT.')
    elif adapter=='mbpp_replay':
        field=source.get('question_field','prompt' if source.get('configuration')=='sanitized' else 'text')
        imports='\n'.join(row.get('test_imports',[]));program=(imports+'\n'+row['code']).strip()
        question=str(row[field]).strip()
        # Published, actually executed assertions clarify function names, indexing,
        # return types and ambiguous contracts; they are training-source inputs,
        # never final evaluation answers. Preserve every assertion verbatim.
        if row.get('test_list'):question+='\nUse the function interface and behavior shown by these published examples:\n'+'\n'.join(row['test_list'])
        response='```python\n'+program+'\n```';reasoning='';messages=[{'role':'user','content':question},{'role':'assistant','content':response}]
        require(source.get('kind')=='replay','Source code without explanation cannot be labeled explanation-verified adaptation.')
    elif adapter=='instruction_pairs':
        question=str(row[source.get('question_field','instruction')]).strip();response=str(row[source.get('response_field','response')]).strip();reasoning='';messages=[{'role':'user','content':question},{'role':'assistant','content':response}]
        require(source.get('kind')=='replay','Native response-only pairs must be labeled replay, not fabricated reasoning.')
    elif adapter=='verified_messages':
        messages=row.get('messages',[])
        require(messages and messages[-1].get('role')=='assistant','Conversation must end with a complete assistant response.')
        require(all(x.get('role') in ['system','user','assistant','tool'] and isinstance(x.get('content'),str) and x['content'].strip() for x in messages),'Malformed conversation.')
        require(any(x['role']=='user' for x in messages),'Missing user prompt.')
        question='\n'.join(x['content'] for x in messages if x['role']=='user');reasoning='';response=messages[-1]['content']
    else:raise ValueError('Choose and implement an audited converter, not an inferred answer format: '+adapter)
    require(question and response and (reasoning or adapter in ['verified_messages','arc_replay','mbpp_replay','instruction_pairs']),'Empty question, explanation or answer.')
    item={'id':source['key']+':'+str(raw['source_id']),'source':source['id'],'source_revision':source['revision'],'source_id':raw['source_id'],'category':source['category'],'kind':source.get('kind','adaptation'),'instruction':question,'reasoning':reasoning,'response':response,'quality_flags':flags,'source_record_sha256':digest(raw['record'])}
    if adapter in ['verified_messages','arc_replay','mbpp_replay','instruction_pairs']:item['messages']=messages
    item['record_hash']=digest(item);return item

def group_near(rows,threshold=.82):
    parent=list(range(len(rows)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(a,b):parent[find(a)]=find(b)
    templates={};grams=[shingles(r['instruction']) for r in rows];freq=Counter(g for x in grams for g in x);index=defaultdict(list);pairs=[]
    for i,row in enumerate(rows):
        template=number_template(row['instruction'])
        if template in templates:union(i,templates[template])
        else:templates[template]=i
        keys=sorted(grams[i],key=lambda g:(freq[g],g))[:8];candidates=set(j for key in keys for j in index[key])
        # Fail rather than silently omit very common-template candidates.
        require(len(candidates)<=5000,'Near-duplicate candidate explosion; refine grouping before proceeding.')
        for j in candidates:
            score=len(grams[i]&grams[j])/max(1,len(grams[i]|grams[j]))
            if score>=threshold:union(i,j);pairs.append({'left':rows[j]['id'],'right':row['id'],'jaccard':score})
        for key in keys:index[key].append(i)
    for i,row in enumerate(rows):row['group']=digest({'representative':rows[find(i)]['id']})
    return pairs

def clean(root,cfg):
    catalog=read_json(Path(root)/'configs/datasets.json');check_receipt(root,'dataset_download',digest(catalog))
    decisions_path=Path(root)/'data/quality_decisions.json';decisions=read_json(decisions_path) if decisions_path.exists() else {}
    inputs={'catalog':catalog,'data_policy':cfg['data'],'code_validation':cfg['code_validation'],'implementation_sha256':file_hash(Path(__file__)),'decisions':decisions,'source_files':{s['key']:file_hash(Path(root)/'data/raw'/s['key']/'records.jsonl') for s in catalog['sources'] if s['enabled']},'evaluation_files':{k:file_hash(Path(root)/cfg['evaluation'][k]) for k in ['development_suite','final_suite']}}
    binding=digest(inputs);cached=Path(root)/'outputs/stages/cleaning.json'
    if cached.exists() and read_json(cached).get('binding')==binding:return check_receipt(root,'cleaning',binding)
    counts=Counter();rows=[];flagged=[];seen={};conflicts=set();audit=[];code_evidence=[]
    for source in [s for s in catalog['sources'] if s['enabled']]:
        rawpath=Path(root)/'data/raw'/source['key']/'records.jsonl';m=read_json(rawpath.parent/'manifest.json');require(file_hash(rawpath)==m['sha256'],'Raw data checksum failed.')
        candidates=[]
        for raw in read_jsonl(rawpath):
            counts['raw']+=1
            if source['id'] in cfg['data'].get('excluded_training_sources',[]):counts['source_policy_excluded']+=1;continue
            strata=cfg['data'].get('excluded_source_strata',{}).get(source['key'],{})
            if any(raw['record'].get(field) in values for field,values in strata.items()):counts['source_stratum_excluded']+=1;continue
            try:item=source_record(source,raw)
            except (ValueError,RuntimeError,TypeError,KeyError) as exc:counts['invalid']+=1;flagged.append({'id':source['key']+':'+str(raw['source_id']),'excluded':True,'reason':str(exc)});continue
            if source['adapter']=='mbpp_replay':
                if cfg['code_validation']['enabled']:
                    from .code_validation import validate_python
                    program='\n'.join(raw['record'].get('test_imports',[]))+'\n'+raw['record']['code']
                    validation=validate_python(program,raw['record'].get('test_list',[]),cfg['code_validation'])
                    code_evidence.append({'id':item['id'],'source_record_sha256':item['source_record_sha256'],'code_sha256':digest(program),'tests_sha256':digest(raw['record'].get('test_list',[])),**validation})
                    counts['code_test_passed']+=int(validation['passed'])
                    if not validation['passed']:counts['code_test_failures']+=1;flagged.append({'id':item['id'],'excluded':True,'evidence':validation});continue
                else:item['quality_flags'].append('code_execution_unverified')
                item['record_hash']=digest({k:v for k,v in item.items() if k!='record_hash'})
            decision=decisions.get(item['id'])
            if decision:
                require(decision.get('record_hash')==item['record_hash'] and decision.get('reviewer') and decision.get('evidence'),'Quality decision must bind to this exact record and include evidence.')
                if decision['decision']=='exclude':counts['reviewed_exclusions']+=1;continue
                require(decision['decision']=='retain','Corrections require a new reviewed source record, not a silent rewrite.')
            if item['quality_flags'] and not decision:flagged.append(item);counts['unresolved_flags']+=1
            key=normalize(item['instruction'])
            if key in seen:
                old=seen[key]
                left_review=decisions.get(old['id'],{})
                if not equivalent_answers(old['response'],item['response']) and not (left_review.get('decision')=='retain' and (decision or {}).get('decision')=='retain'):
                    conflicts.add(key);counts['conflicting_duplicate']+=1;counts['unresolved_flags']+=1;flagged.append({'reason':'different answer representations for an identical prompt; correctness/equivalence needs review, not automatic invalidation','left':old,'right':item,'action':'quarantined pending evidence-bound retain/exclude decisions'})
                else:counts['exact_duplicates']+=1
                continue
            seen[key]=item;rows.append(item);candidates.append(item)
        # Stable hash-priority sampling limits repeated review after exclusions.
        # Audit only complete 512-token-eligible targets, the population that can
        # actually enter training; raw overlength records remain preserved.
        from ..training.model import load_tokenizer
        from .tokenization import encode_row
        if candidates:
            if 'audit_tok' not in locals():audit_tok=load_tokenizer(root,cfg)
            inspected=0
            for row in sorted(candidates,key=lambda r:digest({'seed':cfg['seed'],'id':r['id']})):
                probe=dict(row,group='audit-only')
                try:eligible=encode_row(probe,audit_tok,cfg)['length']<=cfg['max_length']
                except (RuntimeError,ValueError):eligible=False
                if eligible:audit.append(row);inspected+=1
                if inspected>=cfg['data']['source_audit_sample_size']:break
    rows=[r for r in rows if normalize(r['instruction']) not in conflicts];counts['conflicting_prompts_removed']=len(conflicts)
    # Final-suite questions are used only for exclusion, never targets or optimization.
    evalpaths=[Path(root)/cfg['evaluation'][k] for k in ['development_suite','final_suite']]
    require(all(p.is_file() for p in evalpaths),'Prepare distinct development and final suite files before cleaning; final references never enter training.')
    evalrows=[r for p in evalpaths for r in read_jsonl(p)];eg=[shingles(r['query']) for r in evalrows];et={number_template(r['query']) for r in evalrows}
    retained=[]
    for row in rows:
        g=shingles(row['instruction'])
        if number_template(row['instruction']) in et or any(len(g&v)/max(1,len(g|v))>=cfg['data']['near_threshold'] for v in eg):counts['evaluation_overlap']+=1
        else:retained.append(row)
    pairs=group_near(retained,cfg['data']['near_threshold']);counts['retained']=len(retained);counts['near_pairs_grouped']=len(pairs)
    target=Path(root)/'data/cleaned/records.jsonl';save_jsonl(target,retained)
    atomic_json(Path(root)/'reports/quality_flag_packet.json',{'items':flagged,'notice':'Calculator annotation success does not prove explanation correctness. Unresolved valid-looking flags need reasoned decisions, not automatic exclusion.'})
    atomic_json(Path(root)/'reports/source_audit_packet.json',{'samples':audit,'required_judgments':['mathematical_or_factual_correctness','explanation_soundness','ambiguity','provenance'],'judgments_file':'data/source_audit_reviews.json','sampling':'seeded stable hash-priority, 30 per selected source among complete token-eligible targets; not a full raw-population audit'})
    atomic_json(Path(root)/'reports/near_pairs.json',pairs)
    atomic_json(Path(root)/'reports/code_test_evidence.json',{'records':code_evidence,'limitation':'Only published supplied tests; passing is not proof of universal program correctness.'})
    report={'counts':dict(counts),'by_source':dict(Counter(x['source'] for x in retained)),'by_category':dict(Counter(x['category'] for x in retained)),'algorithm':'number-masked 4-gram Jaccard on shared rare-gram candidates; threshold '+str(cfg['data']['near_threshold']),'limitations':'Lexical candidate generation misses semantic paraphrases; template masking can overgroup unrelated numbers. Review all flagged pairs and sample misses. No claim of complete semantic independence.','records_sha256':file_hash(target),'eval_files':{str(p.relative_to(root)):file_hash(p) for p in evalpaths}}
    atomic_json(Path(root)/'reports/quality_report.json',report)
    # Receipt means preprocessing ran, not that the dataset has passed manual QA.
    return receipt(root,'cleaning','passed',{'retained':len(retained),'unresolved_flags':counts['unresolved_flags'],'manual_quality_acceptance':False,'next_action':'Review all flagged records, pair groupings and source samples; then compose.'},binding=binding,artifacts=[target,Path(root)/'reports/quality_report.json',Path(root)/'reports/source_audit_packet.json',Path(root)/'reports/near_pairs.json',Path(root)/'reports/quality_flag_packet.json'])

def compose(root,cfg):
    check_receipt(root,'cleaning');q=read_json(Path(root)/'reports/quality_report.json');require(q['counts'].get('unresolved_flags',0)==0,'Unresolved arithmetic/markup flags remain; review and rerun only affected cleaning.')
    packet=read_json(Path(root)/'reports/source_audit_packet.json')
    review_path=Path(root)/'data/source_audit_reviews.json'
    require(review_path.is_file(),'Source explanation/quality review is pending: inspect reports/source_audit_packet.json and supply hash-bound data/source_audit_reviews.json. Do not mark unreviewed samples accepted.')
    reviews=read_json(review_path)
    for row in packet['samples']:
        review=reviews.get(row['id'],{});require(review.get('record_hash')==row['record_hash'] and review.get('reviewer') and review.get('accepted') is True,'Source sample review missing or failed: '+row['id'])
    approval=read_json(Path(root)/'data/near_pair_review.json');require(approval.get('pairs_sha256')==file_hash(Path(root)/'reports/near_pairs.json') and approval.get('reviewer') and approval.get('grouping_accepted') is True,'Review all near pairs and lexical-method limitations before composition.')
    binding=digest({'cleaned':file_hash(Path(root)/'data/cleaned/records.jsonl'),'reviews':reviews,'pair_review':approval,'policy':cfg['data'],'seed':cfg['seed']});cached=Path(root)/'outputs/stages/composition.json'
    if cached.exists() and read_json(cached).get('binding')==binding:return check_receipt(root,'composition',binding)
    rows=read_jsonl(Path(root)/'data/cleaned/records.jsonl');require(any(r['kind']=='replay' for r in rows),'Verified capability replay is required, not arbitrary teacher answers.')
    # Composition is deterministic and preserves every accepted source record unless
    # an explicit per-category cap is configured. Actual counts, not targets, govern.
    caps=cfg['data']['category_caps'];rng=random.Random(cfg['seed']);rng.shuffle(rows);counts=Counter();selected=[]
    for row in rows:
        cap=caps.get(row['category'])
        if cap is not None and counts[row['category']]>=cap:continue
        counts[row['category']]+=1;selected.append(row)
    require(len(selected)>=1000,'Elice requires at least 1,000 educational examples.')
    path=Path(root)/'data/processed/composed.jsonl';save_jsonl(path,selected)
    return receipt(root,'composition','passed',{'retained':len(selected),'categories':dict(counts),'requested_training_count':[20000,30000],'note':'Target refers to retained training only. Final count is determined after 512-token filtering and group split.'},binding=binding,artifacts=[path])
