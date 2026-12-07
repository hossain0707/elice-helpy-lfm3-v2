"""Separately normalized adaptation/replay CE and aligned frozen-teacher KL."""

def retention_loss(model,batch,cfg):
    import torch
    import torch.nn.functional as F
    kinds=batch.pop('is_replay');inputs={k:v for k,v in batch.items() if k!='labels'};labels=batch['labels'][:,1:]
    # Teacher uses the SAME token context, adapter disabled, eval/no_grad.
    teacher=None;kl_weight=cfg['loss']['kl_weight']
    if kl_weight and kinds.any().item():
        was_training=model.training;model.eval()
        with torch.no_grad(),model.disable_adapter():teacher=model(**inputs,use_cache=False).logits[:,:-1].detach()
        model.train(was_training)
    logits=model(**inputs,use_cache=False).logits[:,:-1];mask=labels.ne(-100)
    require_tokens=mask.sum(dim=1)
    if (require_tokens==0).any():raise ValueError('Every row must have supervised assistant targets.')
    # Chunk the vocabulary softmax by sequence positions; retain full-vocabulary KL.
    losses=[];kls=[];temperature=cfg['loss']['temperature'];chunk=cfg['loss']['logit_chunk_tokens']
    for row in range(labels.shape[0]):
        idx=mask[row].nonzero(as_tuple=False).flatten();ce=logits.new_zeros((),dtype=torch.float32);kl=ce.clone()
        for pos in idx.split(chunk):
            student=logits[row,pos].float();ce=ce+F.cross_entropy(student,labels[row,pos],reduction='sum')
            if teacher is not None and kinds[row]:
                log_teacher=F.log_softmax(teacher[row,pos].float()/temperature,dim=-1)
                log_student=F.log_softmax(student/temperature,dim=-1)
                kl=kl+F.kl_div(log_student,log_teacher,log_target=True,reduction='sum')*temperature**2
        losses.append(ce/len(idx));kls.append(kl/len(idx))
    losses=torch.stack(losses);kls=torch.stack(kls);zero=losses.sum()*0
    adaptation=losses[~kinds].mean() if (~kinds).any() else zero
    replay=losses[kinds].mean() if kinds.any() else zero
    kl=kls[kinds].mean() if kinds.any() else zero
    total=adaptation+cfg['loss']['replay_weight']*replay+kl_weight*kl
    return total,{'adaptation_loss':adaptation.detach().item(),'replay_loss':replay.detach().item(),'kl_loss':kl.detach().item(),'loss':total.detach().item()}
