"""Deterministic pilot sampling and separate study artifact names."""
from collections import Counter, defaultdict
import random
import re
from ..common import require


def suffix(cfg):
    study=cfg.get('pilot',{}).get('study_id','')
    require(not study or re.fullmatch(r'[a-z][a-z0-9_]{0,39}',study), 'Invalid pilot study identifier.')
    return '_'+study if study else ''


def mode_name(mode,cfg):
    return mode+suffix(cfg) if mode.startswith('pilot_') else mode


def proportional_subset(rows,budget,seed,minimum_per_bucket=8):
    """Preserve full-data category/kind proportions, with modest rare-task coverage.

    Unique records only. A small bucket cannot silently shrink the total budget;
    its unused capacity is redistributed by largest proportional deficit.
    """
    require(rows and budget>0 and minimum_per_bucket>=0,'Invalid pilot subset inputs.')
    groups=defaultdict(list)
    for row in rows:groups[(row['category'],row['kind'])].append(row)
    require(len({r['id'] for r in rows})==len(rows),'Duplicate input record IDs.')
    budget=min(budget,len(rows))
    counts={k:min(minimum_per_bucket,len(v)) for k,v in groups.items()}
    require(sum(counts.values())<=budget,'Pilot budget is below declared bucket minima.')
    total=len(rows)
    while sum(counts.values())<budget:
        eligible=[k for k in sorted(groups) if counts[k]<len(groups[k])]
        chosen=max(eligible,key=lambda k:budget*len(groups[k])/total-counts[k])
        counts[chosen]+=1
    rng=random.Random(seed);result=[]
    for key in sorted(groups):
        bucket=list(groups[key]);rng.shuffle(bucket);result.extend(bucket[:counts[key]])
    rng.shuffle(result)
    require(len(result)==budget and len({r['id'] for r in result})==budget,'Incorrect pilot count/duplicate records.')
    return result


def composition(rows,replay_weight):
    counts=Counter(r['kind'] for r in rows)
    a=counts['adaptation'];b=counts['replay']
    return {'records':len(rows),'kind_counts':dict(counts),
        'category_counts':dict(Counter(r['category'] for r in rows)),
        'replay_fraction':b/len(rows),
        'weighted_replay_exposure_fraction':replay_weight*b/(a+replay_weight*b),
        'limitation':'Coefficient-weighted example exposure for microbatch1; not a measured fraction of gradient norms or causal attribution.'}
