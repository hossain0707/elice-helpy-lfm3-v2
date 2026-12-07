"""Explicit execution authorization, separate from experimental acceptance."""
from pathlib import Path
from ..common import read_json,file_hash,digest,require,inside,check_receipt
from .pilot_design import suffix

def full_training_authorization(root,cfg):
    root=Path(root)
    path=root/'configs/full_training_user_override.json'
    if path.exists():
        approval=read_json(path)
        require(approval.get('approved') is True and approval.get('accept_failed_pilot') is True,
                'User override must explicitly accept failed pilot evidence.')
        require(approval.get('authorized_by')=='project owner' and approval.get('user_instruction'),
                'Explicit project-owner instruction is required.')
        require(approval.get('selected_mode')=='pilot_kl','Unreviewed override configuration.')
        require(approval.get('configuration_sha256')==digest(cfg),'User authorization configuration is stale.')
        require(approval.get('artifacts'),'Authorization must bind to actual evidence.')
        for name,expected in approval['artifacts'].items():
            artifact=inside(root,name)
            require(artifact.is_file() and file_hash(artifact)==expected,'Authorization evidence changed/missing: '+name)
        check_receipt(root,'dataset_freeze')
        check_receipt(root,'baseline_review')
        check_receipt(root,'smoke'+suffix(cfg),digest({'configuration':cfg,'frozen_manifest':file_hash(root/'data/processed/frozen_manifest.json')}))
        return {'kind':'user_accepted_pilot_failure','pilot_acceptance_passed':False,
                'authorization_sha256':file_hash(path),'notice':'Owner-authorized experimental full training despite failed native retention; no scientific gate is relabeled passed.'}
    check_receipt(root,'pilot_gate'+suffix(cfg))
    return {'kind':'passed_pilot_gate','pilot_acceptance_passed':True}
