"""Single-A10 gate. Isolate each measured tier so OOM recovery starts fresh."""
import json
import sys
import subprocess
import tempfile
from pathlib import Path
from contextlib import nullcontext

from polish_config import POLISH

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from validate import validate
from v3_model import L, SEED, TrainCTC, adam, load_initial, result_dir, write_json


def inputs(frames, tiers):
    blocks = [torch.tensor(L.block_lengths(frames,c)) for c in tiers]
    return dict(feats=torch.randn(8,frames,560,device="cuda"),
                feat_lens=torch.full((8,),frames,device="cuda"),
                block_lens=torch.nn.utils.rnn.pad_sequence(blocks,batch_first=True).cuda(),
                tier_frames=torch.tensor(tiers,device="cuda"),
                targets=torch.randint(3,25055,(8,frames//3),device="cuda"),
                target_lens=torch.full((8,),frames//3,device="cuda"))


def stress(c,r,recompute):
    L.set_seed(SEED)
    sv=load_initial().to('cuda').train()
    with tempfile.TemporaryDirectory() as tmp:
        dist.init_process_group('nccl',init_method=(Path(tmp)/'rdzv').as_uri(),rank=0,world_size=1)
        net=DistributedDataParallel(TrainCTC(sv,[c] if recompute else []),device_ids=[0],
                                    gradient_as_bucket_view=True,broadcast_buffers=False)
        opt=adam(net.parameters())
        batch=inputs(560,[c]*8)
        torch.cuda.reset_peak_memory_stats()
        record=dict(c=c,r=r,recompute=recompute,oom=False,free_gib=None,steps=0)
        try:
            for step in range(2):
                opt.zero_grad(set_to_none=True)
                for m in range(2):
                    with net.no_sync() if m==0 else nullcontext():
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            loss=net(batch,r)
                        assert torch.isfinite(loss)
                        (loss/2).backward()
                assert all(p.grad is not None for p in net.parameters())
                torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
                opt.step()
                record['steps']+=1
            torch.cuda.synchronize()
            assert len(opt.state)==916
            free,total=torch.cuda.mem_get_info()
            record['free_gib']=(free+torch.cuda.memory_reserved()-torch.cuda.max_memory_reserved())/2**30
        except torch.OutOfMemoryError as exc:
            record.update(oom=True,error=str(exc))
        record['safe']=not record['oom'] and record['free_gib']>=1.5
        write_json(f'pressure_c{c}_r{r}_{int(recompute)}',record)
        dist.destroy_process_group()


def measure(c,r,recompute=False):
    subprocess.run([sys.executable,'-B',__file__,str(c),str(r),str(int(recompute))],check=True)
    return json.loads((result_dir()/f'pressure_c{c}_r{r}_{int(recompute)}.json').read_text())


def main():
    gpu = torch.cuda.get_device_name()
    assert torch.cuda.device_count()==1 and ('A10' in gpu or '3090' in gpu)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    if sys.argv[1:] == ['validate']:
        validate()
        from window_gate import check
        check()
        return
    if len(sys.argv)>1:
        stress(int(sys.argv[1]),int(sys.argv[2]),bool(int(sys.argv[3])))
        return
    subprocess.run([sys.executable,'-B',__file__,'validate'],check=True)
    tiers=[]
    records=[]
    for c in range(5,17):
        for r in range(3):
            record=measure(c,r)
            if r==2 and not record['safe']:
                tiers.append(c)
                record=measure(c,r,True)
            assert record['safe'],record
            records.append(record)
    write_json('summary',dict(passed=True,gpu=gpu,recompute_tiers=tiers,pressure=records))


if __name__=='__main__':
    main()
