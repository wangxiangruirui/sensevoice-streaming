"""Eight-rank training. Resume only pure24 checkpoints from this run."""
import json
import os
from datetime import timedelta

import torch
import torch.distributed as dist
from dev import evaluate_dev
from engine import network, loader, save, restore, update, model_hash
from v3_data import batches,dataset,schedule
from v3_model import L,MODEL,MODEL_SHA,SEED,UPDATES,digest,load_offline,result_dir,write_json


def latest(out):
    checkpoints = [(int(p.stem[4:]),p) for p in out.glob('step[0-9]*.pt')]
    checkpoints.extend((int(p.stem[1:])*UPDATES,p) for p in out.glob('e[0-9]*.pt'))
    return max(checkpoints,default=(0,None))


def recover_log(path,step):
    if not path.exists():
        assert step==0
        return
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as target, path.open() as src:
        for i in range(step):
            line = next(src)
            assert json.loads(line)['step']==i+1
            target.write(line)
    tmp.replace(path)


def replica_hashes(net):
    hashes = [None]*8
    dist.all_gather_object(hashes,model_hash(net.module))
    assert len(set(hashes))==1
    return hashes


def preflight(hashes,rank):
    out = result_dir()
    if rank==0:
        waits = []
        for r in range(8):
            rows = [json.loads(x) for x in (out/f'rank{r}.jsonl').read_text().splitlines()[:50]]
            assert len(rows)==50
            waits.append(sum(x['wait'] for x in rows)/sum(x['wall'] for x in rows))
        import subprocess
        gpu = subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used',
                                       '--format=csv,noheader,nounits'],text=True).splitlines()
        assert len(gpu)==8
        write_json('preflight50',dict(model_digests=hashes,world=8,wait_fractions=waits,
                   gpu_sample=gpu,gpu_timeseries='gpu.csv',snapshot='step000050.pt',optimizer_states=916))


def main():
    rank = int(os.environ['LOCAL_RANK'])
    end = int(os.environ['V3_END'])
    assert end in (8,16,21,24)
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl',timeout=timedelta(minutes=20))
    assert dist.get_rank()==rank and dist.get_world_size()==torch.cuda.device_count()==8
    gpu = torch.cuda.get_device_name(rank)
    assert 'A10' in gpu or '3090' in gpu
    out = result_dir()
    from polish_config import BASE
    assert out == BASE and not list(out.glob('trip_*.json'))
    if rank==0:
        assert digest(MODEL/'model.pt')==MODEL_SHA
    dist.barrier()
    L.set_seed(SEED+rank)
    ds = dataset(rank)
    assert len(ds)==len(range(rank,281241,8))
    sv = load_offline().to(rank).train()
    gate = json.loads((out/'gate1g/summary.json').read_text())
    assert gate['passed'] and gate['gpu'] == gpu
    net,opt = network(sv,gate['recompute_tiers'])
    step,path = latest(out)
    assert step<=end*UPDATES
    logpath = out/f'rank{rank}.jsonl'
    recover_log(logpath,step)
    if path:
        assert restore(net,opt,path,verify=(step==50))==step
    if step==50 and not (out/'preflight50.json').exists():
        preflight(replica_hashes(net),rank)
    dist.barrier()
    if step and step%UPDATES==0 and not (out/f'e{step//UPDATES}_sample.json').exists():
        with torch.random.fork_rng(devices=[rank]):
            evaluate_dev(sv,step//UPDATES,False,rank)
    with logpath.open('a',buffering=1) as log:
        for epoch in range(step//UPDATES,end):
            ds.set_epoch(epoch)
            ds.augment = epoch < 21
            ds.assigned_tiers.clear()
            seq = batches(ds,rank)
            rights = torch.tensor(schedule(epoch),dtype=torch.uint8,device=rank)
            dist.broadcast(rights,src=0)
            rights = rights.tolist()
            cursor = 2*(step%UPDATES)
            source = iter(loader(ds,seq[cursor:],4))
            for i in range(cursor,2*UPDATES,2):
                step = epoch*UPDATES+i//2+1
                record = update(net,opt,source,rights[i:i+2],step)
                log.write(json.dumps(record,allow_nan=False)+'\n')
                if step==50 or step%500==0 or step%UPDATES==0:
                    keep_epoch = step%UPDATES==0 and epoch+1 in (8,16,21,22,23,24)
                    name = f'e{epoch+1}.pt' if keep_epoch else f'step{step:06}.pt'
                    if step==50:
                        live_hashes = replica_hashes(net)
                    save(net,opt,step,out/name)
                    if step==50:
                        assert restore(net,opt,out/name,verify=True)==step
                        assert replica_hashes(net)==live_hashes
                        preflight(live_hashes,rank)
                    if rank==0:
                        for old in sorted(out.glob('step[0-9]*.pt'))[:-2]:
                            if old.name!='step000050.pt':
                                old.unlink()
                    dist.barrier()
            del source
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            with torch.random.fork_rng(devices=[rank]):
                evaluate_dev(sv,epoch+1,False,rank)
    assert step==end*UPDATES
    dist.destroy_process_group()


if __name__=='__main__':
    main()
