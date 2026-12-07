"""Prepare reviewable evaluation candidates from separately approved local records.

Inputs must be independently authored or appropriately licensed, source-linked,
answer-verified JSONL. This compiler never generates or guesses correct answers.
"""
from pathlib import Path
from collections import defaultdict
import random
from ..common import atomic_json,digest,read_jsonl,require,save_jsonl
from .quality import number_template,shingles

def compile_candidates(root,cfg):
    source=Path(root)/'data/test/verified_case_pool.jsonl';require(source.exists(),'Provide source-linked, answer-verified case pool; do not invent references to reach a target count.')
    pool=read_jsonl(source);buckets=defaultdict(list);seen=set()
    for row in pool:
        require(all(row.get(k) for k in ['id','query','reference','category','scoring_notes','source_url','reference_verifier']),'Incomplete evaluation provenance/reference record.')
        key=number_template(row['query'])
        if key in seen:continue
        seen.add(key);buckets[row['category']].append(row)
    dev=[];final=[];rng=random.Random(cfg['seed']);categories=cfg['evaluation']['categories']
    for category in categories:
        rows=buckets[category];rng.shuffle(rows);need=cfg['evaluation']['development_per_category']+cfg['evaluation']['final_per_category'];require(len(rows)>=need,'Insufficient verified candidate cases for '+category)
        n=cfg['evaluation']['development_per_category'];dev.extend(rows[:n]);final.extend(rows[n:need])
    # Candidate groups can still contain paraphrases. Report them for review rather
    # than claiming independent semantic separation from lexical normalization.
    pairs=[]
    for a in dev:
        ga=shingles(a['query'])
        for b in final:
            gb=shingles(b['query']);score=len(ga&gb)/max(1,len(ga|gb))
            if score>=cfg['data']['near_threshold']:pairs.append({'development':a['id'],'final':b['id'],'jaccard':score})
    out=Path(root)/'data/test/candidates';save_jsonl(out/'development.jsonl',dev);save_jsonl(out/'heldout.jsonl',final)
    report={'development_cases':len(dev),'heldout_cases':len(final),'flagged_pairs':pairs,'status':'candidate material, not frozen; review every reference and all overlap pairs before copying to approved suite paths'};atomic_json(Path(root)/'reports/evaluation_candidate_report.json',report);return report
