"""Read-only notebook presentation of actual saved V2 execution artifacts.

No downloads, model loading, optimizer updates, approval changes or training.
Saved outputs carry provenance and must not be described as fresh inference.
"""
from pathlib import Path
import base64,hashlib,json

def _table(headers,rows):
    def clean(v):return str(v).replace('|','\\|').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(clean(v) for v in row)+' |' for row in rows])

def outputs(root,section):
    root=Path(root);sources={}
    required={'environment':'outputs/environment/runtime_manifest.json','acquisition':'reports/downloaded_sources.json','quality':'reports/quality_report.json','examples':'reports/tokenization_audit.json','tokenization':'data/processed/dataset_manifest.json','protocol':'data/test/frozen_protocol.json','smoke':'reports/authorized_compatibility_smoke.json'}
    if section in required and not (root/required[section]).exists():
        message=f'No saved {section} evidence is available yet. Complete its upstream action stage; this presentation cell does not run it.'
        return [{'output_type':'display_data','data':{'text/markdown':message,'text/plain':message},'metadata':{'helpy_provenance':{'origin':'missing_artifact_notice'}}}]
    def load(rel,default=None):
        p=root/rel
        if not p.exists():return default
        raw=p.read_bytes();sources[rel]=hashlib.sha256(raw).hexdigest()
        return json.loads(raw.decode('utf-8'))
    def stage(name):return load('outputs/stages/'+name+'.json',{})
    pieces=[];pictures=[]
    if section=='environment':
        e=load('outputs/environment/runtime_manifest.json',{})
        gpu=e.get('gpus',[{}]);g=gpu[0] if gpu else {}
        pieces.append('### Recorded environment verification\n\n'+_table(['Measurement','Saved result'],[
            ['Python',e.get('python','Not recorded').split('\n')[0]],['Isolated interpreter',e.get('executable','Not recorded')],
            ['Allocated GPU',g.get('name','Not recorded')],['Visible VRAM (GiB)',round(g.get('visible_bytes',0)/2**30,2)],
            ['Accessible logical CPUs',e.get('accessible_cpus','Not recorded')],['CUDA / BF16 support',str(e.get('cuda_available'))+' / '+str(e.get('bf16_supported'))],
            ['Dependency check',e.get('pip_check',{}).get('stdout','Not recorded').strip()],['Environment stage',stage('environment').get('status','Pending')]]))
        pieces.append(_table(['Package','Observed version'],sorted(e.get('packages',{}).items())))
    elif section=='acquisition':
        raw=load('reports/downloaded_sources.json',[]);cfg=load('configs/fine_tuning.json',{})
        excluded=cfg.get('data',{}).get('excluded_training_sources',[])
        pieces.append('### Recorded dataset acquisition and selection\n\n'+_table(['Source','Acquired training records','Use'],[
            [r['source']['id'],r['downloaded_records'],'Comparison only; excluded from training' if r['source']['id'] in excluded else 'Quality-filtered training candidate'] for r in raw]))
        pieces.append(f"**Total acquired:** {sum(r['downloaded_records'] for r in raw):,}. Large sources are bounded samples, not complete source repositories. Only training splits were acquired for adaptation/replay. OpenMath `augmented_math` and Numina `olympiads` strata are excluded by the documented quality policy; raw records remain available. No acquired-source count is presented as the final training count.")
        pieces.append('Acquisition status: **'+stage('dataset_download').get('status','Pending')+'**. License and provenance details remain in `configs/source_approvals.json` and source-card snapshots; dataset-card licensing is not a guarantee that every underlying source has unrestricted rights.')
    elif section=='quality':
        q=load('reports/quality_report.json',{});counts=q.get('counts',{});r=load('data/source_audit_reviews.json',{})
        packet=load('reports/source_audit_packet.json',{});samples=packet.get('samples',[])
        current=sum(r.get(s['id'],{}).get('accepted') is True and r[s['id']].get('record_hash')==s['record_hash'] for s in samples)
        code=load('reports/code_test_evidence.json',{}).get('records',[])
        pieces.append('### Recorded quality verification\n\n'+_table(['Check','Observed result'],[
            ['Raw acquired records',counts.get('raw','Not recorded')],['Source-policy exclusions',counts.get('source_policy_excluded',0)],
            ['Source-stratum exclusions',counts.get('source_stratum_excluded',0)],['Individually reviewed exclusions',counts.get('reviewed_exclusions',0)],
            ['Invalid records filtered',counts.get('invalid',0)],['Exact duplicates removed',counts.get('exact_duplicates',0)],
            ['Cleaned candidates before length filtering',counts.get('retained','Not recorded')],['Unresolved automatic flags',counts.get('unresolved_flags',0)],
            ['Current source-audit acceptance',f'{current}/{len(samples)} hash-bound samples'],['Distinct source samples reviewed (including earlier exclusions)',len(r)],
            ['Supplied programming tests passed',f'{sum(c.get("passed",False) for c in code)}/{len(code)} programs'],
            ['Near-pair graph links grouped',counts.get('near_pairs_grouped',0)]]))
        pieces.append(_table(['Source','Cleaned candidates'],q.get('by_source',{}).items()))
        pieces.append('AI-assisted review inspected complete sampled targets and independently checked the calculations/contracts described in the saved judgments. **Supplied-test success does not prove full program correctness:** independent contract checks identified two additional MBPP defects, which were excluded. All conflicting-answer pairs were reviewed; near pairs use conservative grouping with full graph checks and targeted semantic inspection. Lexical checks can miss paraphrases and can overgroup related but different questions. These checks do not establish an error-free dataset.')
    elif section=='examples':
        audit=load('reports/tokenization_audit.json',{})
        pieces.append('### Actual prepared examples\n\nThese are source/reference training examples, **not generated model answers**. Native serialization and supervised spans are retained in `reports/tokenization_audit.json`.')
        for sample in audit.get('samples',[])[:3]:
            row=sample['original']
            text=f"Instruction: {row['instruction']}\n<reasoning>\n{row['reasoning']}\n</reasoning>\n<response>\n{row['response']}\n</response>" if row['kind']!='replay' else sample['decoded']
            pieces.append(f"**{sample['id']} — {sample['length']} tokens; {row['kind']}**\n\n````text\n{text}\n````")
    elif section=='tokenization':
        m=load('data/processed/dataset_manifest.json',{})
        pieces.append('### Recorded final preprocessing pass\n\n'+_table(['Measurement','Saved value'],[
            ['Maximum complete sequence length',m.get('max_length')],['Random seed',m.get('seed')],['Training examples',m.get('train')],
            ['Validation examples',m.get('validation')],['Retained total',m.get('retained')],['Overlength records excluded intact',m.get('overlength_excluded')],
            ['Adaptation / native replay training examples',str(m.get('training_by_kind',{}))],['Split', '80/20, validation count rounded upward; linked groups remain together'],
            ['Dataset freeze','Completed' if stage('dataset_freeze').get('status')=='passed' else 'Pending'],
            ['Train SHA-256',m.get('train_sha256')],['Validation SHA-256',m.get('validation_sha256')]]))
        pieces.append('Full targets were preserved without truncation. Native thinking is retained for educational adaptation. For response-only replay, the immediate `</think>` token is masked from loss so missing source thoughts do not become a training instruction to stop thinking. Supplied final content and EOS remain supervised. Padding and prompt tokens are masked. **The 20,000–30,000 training-example target was not reached** after quality selection and complete 512-token filtering; the actual smaller counts are reported rather than inflated. Freeze and its count-deviation justification remain separate requirements.')
        p=root/'outputs/charts/data_quality.png'
        if p.exists():
            raw=p.read_bytes();sources['outputs/charts/data_quality.png']=hashlib.sha256(raw).hexdigest();pictures.append(raw)
    elif section=='protocol':
        f=load('data/test/frozen_protocol.json',{});p=load('reports/heldout_provenance.json',{})
        pieces.append('### Recorded evaluation protocol freeze\n\n'+_table(['Item','Saved status'],[
            ['Protocol stage',stage('protocol_freeze').get('status','Pending')],['Development cases','40; eight per category'],
            ['Held-out cases','300; 60 per category'],['Public benchmark cases',p.get('benchmark_cases','Not recorded')],
            ['Computed instruction cases',p.get('computed_instruction_cases','Not recorded')],['Model evaluations','Not yet executed; freezing inputs is not an evaluation result']]))
        pieces.append('The public MMLU subjects provide limited domain proxies; programming questions are conceptual multiple choice, not a comprehensive code-synthesis test. Pretraining contamination cannot be excluded. The 60 computed instruction cases share 12 families and five words, so they are correlated. Published answer keys may contain errors. References, scoring policy and generation settings are frozen before the planned controlled baseline/pilot study; no final model outputs were used to select these inputs.')
    elif section=='smoke':
        s=load('reports/authorized_compatibility_smoke.json',{})
        pieces.append('### Recorded isolated compatibility smoke — not the formal smoke gate\n\n'+_table(['Check','Actual diagnostic result'],[[k,'✓ Verified' if v else 'Not passed'] for k,v in s.get('checks',{}).items()]))
        pieces.append(_table(['Measurement','Observed value'],[
            ['Diagnostic status',s.get('status','Not run')],['Optimizer executions (includes restored branch)',s.get('actual_optimizer_updates')],
            ['Trainable LoRA parameters',s.get('trainable_parameters')],['Short diagnostic sequence lengths',s.get('sequence_lengths')],
            ['Peak allocated VRAM (GiB)',round(s.get('resources',{}).get('gpu_peak_allocated_bytes',0)/2**30,3)],
            ['Restored next-update max difference',s.get('resume_max_absolute_difference')],['Adapter-disabled base-logit max difference',s.get('base_logits_max_absolute_difference')],
            ['Probe weights reused for training',s.get('weights_reused')]]))
        pieces.append('This earlier two-record probe predates the final replay-mask correction and **does not replace the formal frozen-dataset smoke test**. Its isolated optimizer uses zero warmup to test a nonzero first update; the planned training warmup is unchanged. Failed preliminary attempts and the corrected run are retained in logs and isolated smoke folders. Memory from this short batch is not a measured full-training memory requirement. Formal smoke, baseline review and pilot acceptance remain pending.')
    elif section=='status':
        names=[('Environment','environment'),('Model acquisition','model_download'),('Dataset acquisition','dataset_download'),('Cleaning execution','cleaning'),('Composition','composition'),('Tokenization','tokenization'),('Evaluation protocol freeze','protocol_freeze'),('Dataset freeze','dataset_freeze'),('Baseline generation','baseline_generation'),('Baseline semantic review','baseline_review'),('Formal smoke test','smoke'),('Replay pilot','pilot_replay_training'),('Replay + KL pilot','pilot_kl_training'),('Pilot acceptance','pilot_gate'),('Full training','full_training'),('Checkpoint selection','selection'),('Final evaluation','final_review'),('Verified model export','export')]
        rows=[]
        for title,key in names:
            record=stage(key);state=record.get('status')
            rows.append([title,'✓ Recorded pass' if state=='passed' else state or 'Pending',record.get('observed_utc','—')])
        pieces.append('### Current recorded stage status\n\n'+_table(['Stage','Status','Receipt time (UTC)'],rows))
        pending=[]
        if stage('full_training').get('status')!='passed':pending.append('Full-training completion has not passed its recorded gate.')
        if stage('selection').get('status')!='passed':pending.append('A selected trained checkpoint is not yet verified.')
        if stage('final_review').get('status')!='passed':pending.append('Capability preservation/improvement is not yet verified.')
        pieces.append('The isolated compatibility probe is reported separately. A preparation-stage pass does not certify mathematical performance or complete the assessed training. '+' '.join(pending))
    else:raise ValueError('Unknown evidence section: '+section)
    caption='*Recorded V2 execution evidence loaded from saved artifacts; this presentation does not run downloads, inference or training.*'
    data=[{'output_type':'display_data','data':{'text/markdown':'\n\n'.join(pieces+[caption]),'text/plain':'\n\n'.join(pieces+[caption])},'metadata':{'helpy_provenance':{'origin':'saved_v2_execution_artifacts','section':section,'sha256':sources}}}]
    for raw in pictures:data.append({'output_type':'display_data','data':{'image/png':base64.b64encode(raw).decode(),'text/plain':'Recorded dataset distributions from the saved final preprocessing pass.'},'metadata':{'helpy_provenance':{'origin':'saved_v2_chart','sha256':hashlib.sha256(raw).hexdigest()}}})
    return data

def show_evidence(root,section):
    from IPython.display import display
    for output in outputs(root,section):display(output['data'],raw=True,metadata=output['metadata'])
