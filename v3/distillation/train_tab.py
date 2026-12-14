"""Streaming CTC and reference-aligned distillation from the frozen incumbent."""
import json
import math
import os
import time
from collections import Counter, deque
from contextlib import nullcontext
from datetime import timedelta
from statistics import mean

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from arm import OUT, BASELINE, BASELINE_SHA, FIRST, UPDATES, INITIAL_STEPS, progress, save_json
from policy import ALPHA, INITIAL_BETA, LIMIT, PLANNED
from follow import record_decision, resume_weights, next_weights
from engine import loader, restore_rng, rng_state
from polish_config import rights
from v3_model import L, LocalZero, Lookahead, SEED, digest, load_offline, MODEL_SHA
from focus import batches
from v3_data import collate, dataset
from teacher import teacher_model, teacher_logits
from score import score_grid
from reference_kd import reference_kd, smoke



class Student(torch.nn.Module):
    def __init__(self, sv):
        super().__init__()
        self.model = sv.model
        self.modes = (LocalZero(sv), Lookahead(sv, 1), Lookahead(sv, 2))

    def forward(self, batch, right, teacher_output, diagnostics=False):
        mode = self.modes[right]
        out = mode.forward_reference(batch['feats'], batch['feat_lens'], batch['block_lens'],
                                     batch['tier_frames'])
        assert torch.equal(out.out_lens, batch['feat_lens'])
        probs = mode.ctc_log_probs(out.ctc_logits)
        ctc = F.ctc_loss(probs.transpose(0, 1), batch['targets'], out.out_lens,
                         batch['target_lens'], blank=0, reduction='sum', zero_infinity=False)
        distillation = reference_kd(probs, teacher_output, out.out_lens, batch['targets'],
                                    batch['target_lens'], diagnostics=diagnostics,
                                    timing=(int(batch['tier_frames'][0]),right))
        if diagnostics:
            loss, stats = distillation
            return ctc, loss, stats
        return ctc, distillation


def to_gpu(batch):
    assert all((s['requested'], s['actual'], s['covered']) == (10, 10, 0) for s in batch['stats'])
    assert batch['tier_frames'].unique().numel() == 1
    return {k: v.cuda(non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}


def components(net, teacher, b, r, diagnostics=False):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        with torch.no_grad():
            targets = teacher_logits(teacher, b['feats'], b['feat_lens'])
        return net(b, r, targets, diagnostics=diagnostics)


def calibrate(net, teacher, ds, seq, rank):
    assert net.model.training and not teacher.training
    # Use three different batches, each at all three right contexts.
    probes = [ix[:4] for ix in seq if 60 <= max(ds.items[ix[0]]['t_est'],ds.items[ix[-1]]['t_est']) <= 160][:3]
    assert len(probes)==3
    indices = probes[0]
    cpu = collate([ds[i] for i in indices])
    b = to_gpu(cpu)
    # Verify the historical teacher helper against the installed official inference
    # path, including prefix order, four stripped outputs and the clean frame grid.
    class Decoder:
        def decode(self, ids):
            return ''

    n = int(b['feat_lens'][0])
    feats, lens = b['feats'][:1, :n], b['feat_lens'][:1]
    raw_logits = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        with teacher.ctc.ctc_lo.register_forward_hook(lambda mod, args, out: raw_logits.append(out)):
            teacher.inference(feats, lens.clone(), tokenizer=Decoder(), data_type='fbank',
                              device='cuda', language='en', text_norm='woitn')
        aligned = teacher_logits(teacher, feats, lens)
        assert len(raw_logits) == 1 and torch.equal(aligned, raw_logits[0][:, 4:])
    raw_logits.clear()
    del aligned
    head = tuple(net.model.ctc.ctc_lo.parameters())
    records=[]
    for j,ix in enumerate(probes):
        cpu = collate([ds[i] for i in ix])
        b = to_gpu(cpu)
        frames = b['feat_lens'].sum()
        total = frames.clone()
        dist.all_reduce(total)
        for r in range(3):
            with torch.random.fork_rng(devices=[rank]):
                raw,(kd,delay)=components(net,teacher,b,r)
                losses=[raw/((b['target_lens']+1).sum()*dist.get_world_size()),
                        kd*(frames/total),delay*(frames/total)]
                norms=[]
                for i,term in enumerate(losses):
                    grads=torch.autograd.grad(term,head,retain_graph=i<2)
                    for g in grads:
                        dist.all_reduce(g)
                    norms.append(torch.stack([g.norm() for g in grads]).norm().item())
                    del g,grads
                assert all(math.isfinite(n) and n>=0 for n in norms)
                records.append(dict(batch=j,right=r,ctc=norms[0],kd=norms[1],delay=norms[2]))
                del raw,kd,delay,term,losses
    c,k,t=[mean(row[key] for row in records) for key in ('ctc','kd','delay')]
    assert min(c,k,t)>0
    alpha, beta = ALPHA, INITIAL_BETA
    if rank==0:
        save_json('calibration.json',dict(alpha=alpha,beta=beta,parameters='ctc.ctc_lo weight and bias',
             weighted_ratio=alpha*k/c,delay_ratio=beta*t/c,mode='probe_only',
             probes=records,teacher_parity=True))
    return alpha,beta


def lr_at(step):
    if step <= 200:
        return 1e-6 + (4e-6 - 1e-6) * (step-1)/199
    if step > INITIAL_STEPS:
        return 1e-6
    return 1e-6 + (4e-6 - 1e-6) * (1+math.cos(math.pi*(step-200)/(INITIAL_STEPS-200)))/2


def subbatches(b, cpu_lengths):
    batch_size, n, _ = b['feats'].shape
    # collate_stream pads both targets and block_lens batch-first.
    assert b['targets'].ndim == b['block_lens'].ndim == 2
    assert all(v.shape[0] == batch_size for v in b.values())
    width = max(1, min(batch_size, 1400 // n))
    for start in range(0, batch_size, width):
        rows = slice(start, start + width)
        part = {k: v[rows] for k, v in b.items()}
        end = int(cpu_lengths[rows].max())
        part['feats'] = part['feats'][:, :end]
        yield part, start + width >= batch_size


def update(net, opt, teacher, alpha, logical, right_pair, step, diagnostics=False):
    # Preserve v3 per-micro CTC normalization. reference KD is the valid-frame mean
    # across both logical microbatches and all eight ranks.
    alpha,beta = alpha
    local_frames = sum(int(b['feat_lens'].sum()) for b in logical)
    global_frames = torch.tensor(local_frames, device='cuda')
    dist.all_reduce(global_frames)
    frame_scale = dist.get_world_size() / global_frames.item()
    opt.zero_grad(set_to_none=True)
    totals = torch.zeros(3, device='cuda')
    stats = Counter()
    for micro, (cpu, r) in enumerate(zip(logical, right_pair)):
        b = to_gpu(cpu)
        assert len(cpu['feat_lens']) == 8 and 5 <= int(cpu['tier_frames'][0]) <= 16
        denom = (cpu['target_lens']+1).sum().item() * len(logical)
        for part, last_part in subbatches(b, cpu['feat_lens']):
            last = micro == len(logical)-1 and last_part
            with nullcontext() if last else net.no_sync():
                if diagnostics:
                    raw, (kd, delay), subbatch_stats = components(net, teacher, part, r, diagnostics=True)
                    stats.update(subbatch_stats)
                else:
                    raw, (kd, delay) = components(net, teacher, part, r)
                ctc = raw / denom
                scaled_kd = kd * (part['feat_lens'].sum() * frame_scale)
                scaled_time = delay * (part['feat_lens'].sum()*frame_scale)
                (ctc + alpha * scaled_kd + beta * scaled_time).backward()
                totals += torch.stack([ctc.detach(), scaled_kd.detach(), scaled_time.detach()])
    params = list(net.parameters())
    assert len(params) == 916 and all(p.grad is not None for p in params)
    norm = torch.nn.utils.clip_grad_norm_(params, 5., error_if_nonfinite=True).item()
    dist.all_reduce(totals)
    ctc, kd, delay = (totals / dist.get_world_size()).tolist()
    loss = ctc + alpha * kd + beta * delay
    assert math.isfinite(loss)
    lr = lr_at(step)
    opt.param_groups[0]['lr'] = lr
    opt.step()
    torch.cuda.synchronize()
    record = dict(step=step, ctc=ctc, kd=kd, weighted_kd=alpha*kd, delay=delay, weighted_delay=beta*delay, loss=loss,
                grad_norm=norm, lr=lr, global_frames=global_frames.item())
    if diagnostics:
        names = ('matched_words', 'reference_words', 'matched_subwords',
                 'candidate_subwords', 'excluded_by_window', 'focused_subwords')
        values = torch.tensor([stats[k] for k in names], device='cuda')
        dist.all_reduce(values)
        record.update({f'kd_{k}': v for k, v in zip(names, values.tolist())})
    return record


def snapshot(net, opt, step, alpha, rank):
    rng = [None]*dist.get_world_size()
    dist.all_gather_object(rng, rng_state(rank))
    if rank == 0:
        L.save_checkpoint(str(OUT/'latest.pt'), dict(model=net.module.model.state_dict(),
                          optimizer=opt.state_dict(), step=step, alpha=alpha, rng_by_rank=rng,
                          source_sha256=BASELINE_SHA, seed=SEED, planned_steps=INITIAL_STEPS))
    dist.barrier()


def save_config(oracle):
    save_json('config.json', dict(initial=str(BASELINE), initial_sha256=BASELINE_SHA, teacher_sha256=MODEL_SHA,
                  teacher_prefix=[4,1,2,15], stripped_positions=4, input='shared clean polish features',
                  chunk=[5,16], tier_weight='3 for 5/6/7/9/11/16, 1 otherwise', right=[0,1,2], history_multiplier=3, history_floor_frames=30, pos_offset=4,
                  window_ms=350, frame_shift_ms=60, window_type='absolute paired peak displacement',
                  temperature=1.0, vocabulary=25055, blank_id=0,
                  method='reference_word_and_subword_alignment_with_first_emission_risk',
                  timing='CTC posterior expected first emission late blocks, teacher correct aligned subwords, all peak offsets, 1 frame slack, clipped at end',
                  alpha=ALPHA, initial_beta=INITIAL_BETA, limit=LIMIT,
                  reduction='sum eligible KL across both microbatches and all ranks / total valid frames',
                  ctc='complete human transcript, including words excluded from teacher KD',
                  distillation='KL(teacher greedy peak || student Viterbi peak) for the same reference subword, '
                               'only on correctly decoded teacher words with identical tokenization',
                  lexical_bonus=dict(weight=1.5, min_teacher_prob=0.8, max_student_conditional_prob=0.65),
                  planned_epochs=PLANNED, planned_steps=INITIAL_STEPS, global_batch=128, warmup=200, peak_lr=4e-6, end_lr=1e-6,
                  optimizer='AdamW', betas=[.9,.98], weight_decay=.01, clip=5., seed=SEED,
                  gpu=torch.cuda.get_device_name(), smoke_oracle=oracle))


def archive_baseline():
    import shutil
    archive = OUT / 'baseline_archive'
    archive.mkdir(exist_ok=True)
    shutil.copyfile(BASELINE, archive/'best_streaming_ctc.pt')
    shutil.copyfile(BASELINE.parent/'recipe.json', archive/'recipe.json')
    assert digest(archive/'best_streaming_ctc.pt') == BASELINE_SHA


def main():
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', timeout=timedelta(minutes=30))
    assert dist.get_world_size() == torch.cuda.device_count() == 8 and rank == dist.get_rank()
    torch.backends.cuda.matmul.allow_tf32 = False
    L.set_seed(SEED + rank)
    resume_epoch = int(os.environ.get('SV_TAB_RESUME_EPOCH', FIRST))
    previous_step = (resume_epoch-FIRST) * UPDATES
    log_path = OUT/f'rank{rank}.jsonl'
    checkpoint = None
    progress('smoke', step=previous_step)
    from delay import oracle as timing_oracle
    oracle = smoke('cuda')
    oracle['delay_max_error'] = timing_oracle()
    dist.barrier()
    if resume_epoch == FIRST:
        if rank == 0:
            assert digest(BASELINE) == BASELINE_SHA
            save_config(oracle)
        weights = torch.load(BASELINE, mmap=True, map_location='cpu', weights_only=True)
        assert weights and all(torch.is_tensor(v) for v in weights.values())
    else:
        assert FIRST < resume_epoch < LIMIT
        assert (OUT/f'dev_e{resume_epoch}.json').is_file()
        checkpoint = torch.load(OUT/'latest.pt', mmap=True, map_location='cpu', weights_only=False)
        assert (checkpoint['step'], checkpoint['source_sha256'], checkpoint['seed']) == (previous_step, BASELINE_SHA, SEED)
        assert len(checkpoint['rng_by_rank']) == dist.get_world_size()
        assert checkpoint['planned_steps'] == INITIAL_STEPS
        if rank == 0:
            prior = torch.load(OUT/f'e{resume_epoch}.pt', mmap=True, map_location='cpu', weights_only=True)
            assert prior.keys() == checkpoint['model'].keys()
            assert all(torch.equal(v, checkpoint['model'][k]) for k, v in prior.items())
            del prior
        with log_path.open('rb') as previous_log:
            previous_log.seek(max(0, log_path.stat().st_size - 8192))
            assert json.loads(previous_log.read().splitlines()[-1])['step'] == previous_step
        weights = checkpoint['model']
        progress('resuming', epoch=resume_epoch+1, step=previous_step, total_steps=max(INITIAL_STEPS, previous_step+UPDATES))
    dist.barrier()
    sv = load_offline()
    sv.model.load_state_dict(weights, strict=True)
    del weights
    if checkpoint is None and rank == 0:
        archive_baseline()
    dist.barrier()
    sv.to(rank).train()
    net = Student(sv)
    teacher = teacher_model()
    assert not teacher.training and not any(p.requires_grad for p in teacher.parameters())
    assert [teacher.lid_dict['en'], 1, 2, teacher.textnorm_dict['woitn']] == [4,1,2,15]
    ds = dataset(rank)
    ds.augment = False
    assert len(ds) == len(range(rank, 281241, 8))
    if checkpoint is None:
        ds.set_epoch(FIRST)
        alpha = calibrate(net, teacher, ds, batches(ds, rank, SEED, UPDATES), rank)
        score_grid(sv, 'dev', FIRST, BASELINE_SHA)
        if rank==0:
            baseline=json.loads((OUT/'dev_e40.json').read_text())
            assert max(map(abs,baseline['historical_error_deltas'].values()))<=3
        dist.barrier()
    else:
        alpha = resume_weights(OUT, resume_epoch, checkpoint['alpha'])
    net = DDP(net, device_ids=[rank], gradient_as_bucket_view=True, broadcast_buffers=False)
    opt = torch.optim.AdamW(net.parameters(), lr=lr_at(1), betas=(.9,.98), weight_decay=.01)
    if checkpoint is not None:
        opt.load_state_dict(checkpoint['optimizer'])
        assert len(opt.state) == len(tuple(net.parameters()))
        assert all(int(state['step'].item()) == previous_step for state in opt.state.values())
        assert math.isclose(opt.param_groups[0]['lr'], lr_at(previous_step), rel_tol=1e-10)
        restore_rng(checkpoint['rng_by_rank'][rank], rank)
        del checkpoint
        dist.barrier()
        if rank == 0:
            save_json(f'restored_e{resume_epoch}.json', dict(epoch=resume_epoch, step=previous_step,
                      next_lr=lr_at(previous_step+1), weights=alpha, ranks=dist.get_world_size(),
                      optimizer_states=len(opt.state), rng_restored=True))
    durations = deque(maxlen=80)
    with log_path.open('a' if previous_step else 'x', buffering=1) as log:
        for epoch in range(resume_epoch+1, LIMIT+1):
            net.train()
            assert sv.model.training and not teacher.training
            ds.set_epoch(epoch-1)
            ds.assigned_tiers.clear()
            source = iter(loader(ds, batches(ds, rank, SEED, UPDATES), 4))
            schedule = rights(epoch-1, SEED)
            for i in range(UPDATES):
                tick = time.perf_counter()
                logical = [next(source), next(source)]
                step = (epoch-FIRST-1)*UPDATES+i+1
                rpair = schedule[2*i:2*i+2]
                record = update(net,opt,teacher,alpha,logical,rpair,step, diagnostics=i < 3 or step % 100 == 0)
                wall = time.perf_counter()-tick
                assert math.isfinite(wall) and wall > 0
                durations.append(wall)
                record.update(epoch=epoch, alpha=alpha[0], beta=alpha[1], seconds=wall, time=time.time(), R=rpair,
                              C=[int(b['tier_frames'][0]) for b in logical])
                log.write(json.dumps(record, allow_nan=False)+'\n')
                if rank == 0 and (i < 3 or step%10 == 0 or i+1 == UPDATES):
                    progress('training', epoch=epoch, step=step, seconds_per_step=mean(durations),
                             total_steps=max(INITIAL_STEPS, (epoch-FIRST)*UPDATES),
                             alpha=alpha[0], beta=alpha[1], ctc=record['ctc'], weighted_kd=record['weighted_kd'], weighted_delay=record['weighted_delay'],
                             **{k: v for k, v in record.items() if k.startswith('kd_')})
                if step <= previous_step + 3:
                    assert record['weighted_delay']>=0 and record['weighted_kd']>0
                    dist.barrier()
                if step == previous_step + 3 and rank == 0:
                    assert record['weighted_delay']>0 and record['kd_matched_subwords']>0
                    receipt = f'resume_smoke_e{resume_epoch}.json' if previous_step else 'smoke.json'
                    save_json(receipt, dict(steps=step, passed=True, oracle=oracle,
                              optimizer_steps_per_second=1/mean(durations), last_update=record,
                              peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30))
                if step%500 == 0 or i+1 == UPDATES:
                    snapshot(net,opt,step,alpha,rank)
            del source
            opt.zero_grad(set_to_none=True)
            if rank == 0:
                path = OUT/f'e{epoch}.pt'
                L.save_checkpoint(str(path), sv.model.state_dict())
            dist.barrier()
            fingerprint = [digest(path) if rank == 0 else None]
            dist.broadcast_object_list(fingerprint)
            score_grid(sv,'dev',epoch,fingerprint[0],mean(durations))
            # Only rank zero reads the dev grid. All ranks get the same decision
            # before constructing another loader or taking another optimizer step.
            message = [None]
            if rank == 0:
                message[0] = record_decision(OUT, epoch, alpha, save_json)
            dist.broadcast_object_list(message)
            if message[0]['stop']:
                break
            alpha = next_weights(message[0])
    progress('selection', epoch=epoch, step=step)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
