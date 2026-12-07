"""Eight clean epochs, with the same DDP update and per-rank recovery as E24."""
import json
import os
from datetime import timedelta

import torch
import torch.distributed as dist

from dev import evaluate_dev
from engine import loader, network, restore, save, update
from polish_config import FIRST, FULL, OUT, POLISH, STEPS, UPDATES, rights
from train import recover_log
from v3_data import batches, dataset
from v3_model import L, SEED, load_initial, model_hash, result_dir


def latest():
    paths = [*OUT.glob('step[0-9]*.pt'), *OUT.glob('resume_epoch_*.pt')]
    def position(path):
        return int(path.stem.removeprefix('step').removeprefix('resume_epoch_'))
    return max(((position(path), path) for path in paths), default=(0, None))


def finish_epoch(sv, step, rank):
    epoch = FIRST + step // UPDATES
    plans = [None]
    if rank == 0:
        model_path = OUT / f'e{epoch}.pt'
        fingerprint = model_hash(sv.model)
        if not model_path.exists():
            L.save_checkpoint(str(model_path), dict(model=sv.model.state_dict(), global_step=step,
                                                    model_digest=fingerprint))
        plans[0] = (fingerprint, [full for full in (False, True) if (not full or epoch in FULL)
                                  and not (OUT / f'e{epoch}_{"full" if full else "sample"}.json').exists()])
    dist.broadcast_object_list(plans)
    fingerprint, pending = plans[0]
    with torch.random.fork_rng(devices=[rank]):
        for full in pending:
            evaluate_dev(sv, epoch, full, rank, weights_digest=fingerprint)


def main():
    assert POLISH and result_dir() == OUT and not list(OUT.glob('trip_*.json'))
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', timeout=timedelta(minutes=25))
    assert dist.get_world_size() == torch.cuda.device_count() == 8 and rank == dist.get_rank()
    torch.backends.cuda.matmul.allow_tf32 = False
    L.set_seed(SEED + rank)
    ds = dataset(rank)
    ds.augment = False
    assert len(ds) == len(range(rank, 281241, 8))
    gate = json.loads((OUT/'gate1g/summary.json').read_text())
    assert gate['passed'] and gate['gpu'] == torch.cuda.get_device_name(rank)
    sv = load_initial().to(rank).train()
    net, opt = network(sv, gate['recompute_tiers'])
    assert not opt.state
    step, path = latest()
    if path:
        assert restore(net, opt, path) == step
    logpath = OUT / f'rank{rank}.jsonl'
    recover_log(logpath, step)
    if step and step % UPDATES == 0:
        finish_epoch(sv, step, rank)

    with logpath.open('a', buffering=1) as log:
        for epoch_idx in range(FIRST + step // UPDATES, FIRST + 8):
            ds.set_epoch(epoch_idx)
            ds.assigned_tiers.clear()
            cursor = 2 * (step % UPDATES)
            source = iter(loader(ds, batches(ds, rank)[cursor:], 4))
            schedule = rights(epoch_idx, SEED)
            for i in range(cursor, 2 * UPDATES, 2):
                step += 1
                record = update(net, opt, source, schedule[i:i+2], step)
                log.write(json.dumps(record, allow_nan=False) + '\n')
                if step % 500 == 0:
                    save(net, opt, step, OUT / f'step{step:06}.pt')
                    if rank == 0:
                        for old in sorted(OUT.glob('step[0-9]*.pt'))[:-2]:
                            old.unlink()
            del source
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            save(net, opt, step, OUT / f'resume_epoch_{step:06}.pt')
            if rank == 0:
                for old in sorted(OUT.glob('resume_epoch_*.pt'))[:-1]:
                    old.unlink()
            finish_epoch(sv, step, rank)
    assert step == STEPS
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
