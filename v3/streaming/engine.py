"""Shared production and single-GPU update, checkpoint and restore paths."""
import os
import time
import random
import numpy as np
from contextlib import nullcontext
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from v3_model import L, MODEL_SHA, result_dir, write_json, UPDATES, SEED
from v3_model import TrainCTC, rate, model_hash, TOTAL
from v3_data import collate, worker_init_fn


from polish_config import E24_SHA, POLISH

SOURCE = E24_SHA if POLISH else MODEL_SHA
VERSION = 'v3.1-polish8' if POLISH else 'v3.1-pure24'


def rng_state(rank):
    return dict(torch_cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(rank),
                python=random.getstate(),numpy=np.random.get_state())


def restore_rng(saved,rank):
    torch.set_rng_state(saved["torch_cpu"])
    torch.cuda.set_rng_state(saved["cuda"],rank)
    random.setstate(saved["python"])
    np.random.set_state(saved["numpy"])
    now = rng_state(rank)
    assert torch.equal(now["cuda"],saved["cuda"]) and torch.equal(now["torch_cpu"],saved["torch_cpu"])
    assert now["python"]==saved["python"] and np.array_equal(now["numpy"][1],saved["numpy"][1])
    assert now["numpy"][0]==saved["numpy"][0] and now["numpy"][2:]==saved["numpy"][2:]


def loader(ds, seq, workers):
    return DataLoader(ds,batch_sampler=seq,num_workers=workers,prefetch_factor=2,pin_memory=True,
                      generator=torch.Generator().manual_seed(SEED),worker_init_fn=worker_init_fn,
                      collate_fn=collate)


def network(sv, recompute_tiers):
    net = DistributedDataParallel(TrainCTC(sv,recompute_tiers),device_ids=[torch.cuda.current_device()],
                                  broadcast_buffers=False,gradient_as_bucket_view=True)
    opt = torch.optim.AdamW(net.parameters(),lr=rate(1),betas=(.9,.98),eps=1e-8,weight_decay=.01)
    return net,opt


def fuse(value,step,kind,context):
    finite = torch.isfinite(value).all().int()
    dist.all_reduce(finite,op=dist.ReduceOp.MIN)
    if not finite.item():
        write_json(f'trip_{step}_{dist.get_rank()}',dict(step=step,reason=kind,context=context,
                                                        value=str(value.detach().cpu())))
        dist.barrier()
        raise FloatingPointError(kind)


def update(net,opt,source,rights,step):
    start = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    wait = 0.
    parts = []
    context = []
    for micro,r in enumerate(rights):
        tick = time.perf_counter()
        batch = next(source)
        wait += time.perf_counter()-tick
        batch = {k:v.cuda(non_blocking=True) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
        if POLISH:
            assert all((s['requested'], s['actual'], s['covered']) == (10, 10, 0) for s in batch['stats'])
        tiers = batch['tier_frames'].tolist()
        assert len(tiers)==8 and len(set(tiers))==1
        context.append(dict(ids=batch.get('utt_ids',[]),C=tiers[0],R=r,lengths=batch['feat_lens'].tolist()))
        with net.no_sync() if micro==0 else nullcontext():
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss = net(batch,r)
            fuse(loss,step,'nonfinite loss',context)
            (loss/2).backward()
        parts.append(loss.item())
    params = list(net.parameters())
    assert len(params)==916 and all(p.grad is not None for p in params)
    norm = torch.nn.utils.clip_grad_norm_(params,5.)
    fuse(norm,step,'nonfinite gradient norm',context)
    opt.param_groups[0]['lr'] = rate(step)
    opt.step()
    torch.cuda.synchronize()
    return dict(step=step,lr=rate(step),norm=norm.item(),micro_losses=parts,loss=sum(parts)/len(parts),wait=wait,
                wall=time.perf_counter()-start,micros=context)


def save(net,opt,step,path):
    rank = dist.get_rank()
    states = [None]*dist.get_world_size()
    dist.all_gather_object(states,rng_state(rank))
    if rank==0:
        module = net.module
        L.save_checkpoint(str(path),dict(model=module.model.state_dict(),
            optimizer=opt.state_dict(),global_step=step,rng_by_rank=states,epoch=step//UPDATES,
            epoch_microbatch_cursor=2*(step%UPDATES),model_digest=model_hash(module.model),
            schedule_steps=TOTAL,source_sha256=SOURCE,seed=SEED,version=VERSION,lr=rate(step)))
    dist.barrier()


def restore(net,opt,path,verify=False):
    ck = torch.load(path,map_location='cpu',mmap=True,weights_only=False)
    step = ck['global_step']
    assert ck['version']==VERSION and ck['source_sha256']==SOURCE and ck['seed']==SEED
    assert (ck['schedule_steps'],ck['lr'],ck['epoch'],ck['epoch_microbatch_cursor'])==(
        TOTAL,rate(step),step//UPDATES,2*(step%UPDATES))
    module = net.module
    module.model.load_state_dict(ck['model'],strict=True)
    opt.load_state_dict(ck['optimizer'])
    assert len(opt.state)==916 and len(ck['model'])==916
    assert len(ck['rng_by_rank'])==dist.get_world_size()
    if verify:
        assert model_hash(module.model)==ck['model_digest']
        for p,idx in zip(opt.param_groups[0]['params'],ck['optimizer']['param_groups'][0]['params'],strict=True):
            st = opt.state[p]
            assert int(st['step'])==step
            for k in ('exp_avg','exp_avg_sq'):
                assert torch.equal(st[k].cpu(),ck['optimizer']['state'][idx][k])
                assert torch.isfinite(ck['optimizer']['state'][idx][k]).all()
    restore_rng(ck['rng_by_rank'][dist.get_rank()],dist.get_rank())
    return step
