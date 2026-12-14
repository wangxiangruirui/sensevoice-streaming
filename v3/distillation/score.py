"""Full v3 reference WER grid and v3 public single-stream waveform replay."""
import json
import os
import time
from collections import Counter
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from arm import OUT, ORIGINAL, FIRST, UPDATES, BASELINE_SHA, BASELINE, save_json, progress
from follow import final_plan
from pairing import reduce_pairs
from policy import priority, select, measures
from v3_model import L, PROJECT, MODEL, LocalZero, Lookahead, SEED, digest
from v3_data import worker_init_fn
from polish_config import mean18
from dev import SUBSETS, FULL_PAIRS
import test_eval as v3test


def load(name):
    return json.loads((OUT/name).read_text())


def tokenizer():
    return L.SpTokenizer(str(MODEL/'chn_jpn_yue_eng_ko_spectok.bpe.model'), str(MODEL/'tokens.json'))


def manifest(split):
    with (PROJECT/f'data/manifest_{split}.jsonl').open() as stream:
        return [json.loads(line) for line in stream]


@torch.inference_mode()
def score_grid(sv, split, epoch, fingerprint, pace=None, label=None):
    rank = dist.get_rank()
    dev = split == 'dev'
    limits = SUBSETS if dev else v3test.LIMITS
    phase = 'dev' if dev else 'test_wer'
    step = (epoch-FIRST)*UPDATES
    fields = dict(epoch=epoch, step=step, seconds_per_step=pace)
    progress(phase, **fields)
    started = time.monotonic()
    old_training = sv.model.training
    sv.eval()
    fe = L.StreamingFrontend(str(MODEL/'am.mvn'), dither=0.)
    assert fe.backend == 'funasr_wavfrontend'
    tok = tokenizer()
    all_items = manifest(split)
    by_id={u['utterance_id']:u for u in all_items}
    timing, paired = {}, {}
    index = {u['utterance_id']: i for i, u in enumerate(all_items)}
    assert len(index) == len(all_items)
    modes = (LocalZero(sv), Lookahead(sv,1), Lookahead(sv,2))
    cells = {}
    for k, (subset, expected) in enumerate(limits.items()):
        rows = [dict(utt_id=u['utterance_id'], audio=u['audio_path'], subset=subset,
                     num_samples=u['num_samples'], transcript=u['transcript'], words=[])
                for u in all_items if u['subset']==subset]
        ds = L.LibriSpeechStreamDataset(rows,tok,fe,[5],seed=SEED,fixed_tier=5)
        n, words = expected[:2]
        assert len({u['utt_id'] for u in rows}) == len(ds) == n
        order = list(L.BucketBatchSampler([u['t_est'] for u in ds.items], 8, SEED, 0))
        assert sorted(i for batch in order for i in batch) == list(range(n))
        loader = DataLoader(ds,batch_sampler=order[rank::8],num_workers=2,collate_fn=L.collate_stream,
                            worker_init_fn=worker_init_fn,
                            generator=torch.Generator().manual_seed(SEED+rank))
        counts = {pair:Counter() for pair in FULL_PAIRS}
        delays = {pair: [] for pair in FULL_PAIRS}
        for bi, b in enumerate(loader,1):
            lens = b['feat_lens'].cuda()
            feats = b['feats'].cuda()
            lengths = b['feat_lens'].tolist()
            refs = [L.normalize_hyp(L.norm_text(x)) for x in b['transcripts']]
            cache = {}
            for c,r in FULL_PAIRS:
                blocks = torch.nn.utils.rnn.pad_sequence([torch.tensor(L.block_lengths(t,c)) for t in lengths],
                                                          batch_first=True).cuda()
                logits = modes[r].forward_reference(feats,lens,blocks,torch.full_like(lens,c)).ctc_logits
                pred = logits.argmax(-1).cpu().tolist()
                del logits
                count = counts[c,r]
                for idx, (seq, t, ref) in enumerate(zip(pred,lengths,refs)):
                    ids = tuple(L.greedy_decode(seq[:t]))
                    if dev:
                        item=by_id[b['utt_ids'][idx]]
                        ns=item['num_samples']
                        times=[min(ns,880+960*(c+r-1+c*(j//c)))/16 for j in range(t)]
                        matches = v3test.matches(seq[:t], times, ns/16, item, tok.tokens)
                        offset = index[item['utterance_id']] << 24
                        delays[c, r].extend((offset+i, last, word)
                                            for i, (last, word) in matches.items())
                    key = (idx,ids)
                    if key not in cache:
                        hyp = L.normalize_hyp(tok.decode(list(ids)))
                        a = v3test.align(ref,hyp) if hyp != ref else {'del':0,'ins':0,'sub':0}
                        cache[key] = (a['del'],a['ins'],a['sub'])
                    d,i,s = cache[key]
                    count.update(utts=1,words=len(ref),D=d,I=i,S=s)
            if rank == 0 and (bi % 10 == 0 or bi == len(loader)):
                fraction = (k+bi/len(loader))/len(limits)
                progress(phase, **fields, fraction=fraction,
                         phase_eta_seconds=(time.monotonic()-started)*(1/fraction-1))
        if dev:
            import numpy as np
            arrays = {pair: np.asarray(v, dtype=np.float64).reshape(-1, 3)
                      for pair, v in delays.items()}
            parts = [None]*dist.get_world_size()
            with torch.inference_mode(False):
                dist.all_gather_object(parts, arrays)
            if rank == 0:
                paired.update(reduce_pairs(parts, subset, OUT, epoch == FIRST))
                timing[subset] = paired[subset+'_c5_r0']['all_correct']
            del parts, arrays, delays
        keys = ('utts','words','D','I','S')
        totals = torch.tensor([[counts[p][k] for k in keys] for p in FULL_PAIRS],
                              device='cuda' if dist.get_backend()=='nccl' else 'cpu')
        dist.all_reduce(totals)
        for (c,r), values in zip(FULL_PAIRS,totals.tolist()):
            row = dict(zip(keys,values))
            assert (row['utts'],row['words'])==(n,words)
            errors = row['D']+row['I']+row['S']
            cells[f'{subset}_c{c}_r{r}'] = dict(**row, errors=errors,wer=100*errors/words)
    if rank == 0:
        result = dict(epoch=epoch, sha256=fingerprint, cells=cells, elapsed_seconds=time.monotonic()-started)
        if dev:
            result['mean18'] = mean18(cells)
            result['audio_c5_r0']=timing
            result['paired_dev']=paired
            result['mean36']=measures(result)['wer']
            if epoch == FIRST:
                historical = json.loads((ORIGINAL/'dev_e40.json').read_text())['cells']
                result['historical_baseline_mean18'] = mean18(historical)
                result['historical_error_deltas'] = {k:v['errors']-historical[k]['errors'] for k,v in cells.items()}
        name = 'dev_' + (label or f'e{epoch}') + '.json' if dev else 'test_wer.json'
        save_json(name, result)
    dist.barrier()
    sv.train(old_training)


def average(plan):
    # One predefined alternative. Include the incumbent and up to two
    # best new epochs. Require independent full-dev scoring before export.
    epochs = sorted(plan['schedule'], key=lambda e: priority(plan['metrics'][e]))[:2]
    weights = torch.load(BASELINE, map_location='cpu', mmap=True, weights_only=True)
    result = {k: value.clone() for k, value in weights.items()}
    del weights
    for epoch in epochs:
        path = OUT / f'e{epoch}.pt'
        assert digest(path) == load(f'dev_e{epoch}.json')['sha256']
        state = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
        assert result.keys() == state.keys()
        for key, value in state.items():
            if value.is_floating_point():
                assert value.dtype == torch.float32
                result[key].add_(value)
            else:
                assert torch.equal(result[key], value)
        del state
    for value in result.values():
        if value.is_floating_point():
            value.div_(1 + len(epochs))
    L.save_checkpoint(str(OUT/'avg.pt'), result)
    save_json('average.json', dict(epochs=[FIRST, *epochs], sha256=digest(OUT/'avg.pt')))


def freeze(plan):
    import shutil
    label, recommended, avg = select(OUT, plan)
    path = OUT / (label+'.pt')
    fingerprint = digest(path)
    assert load(f'dev_{label}.json')['sha256'] == fingerprint
    assert load('dev_e40.json')['sha256'] == BASELINE_SHA
    tmp = OUT / 'best_streaming_ctc.tmp'
    shutil.copyfile(path, tmp)
    assert digest(tmp) == fingerprint
    tmp.replace(OUT / 'best_streaming_ctc.pt')
    save_json('selection.json', dict(label=label, sha256=fingerprint, source_sha256=fingerprint,
              recommended=recommended, stop=plan['stop'], last_epoch=plan['epoch'],
              candidates={**{f'e{k}':v for k,v in plan['metrics'].items()}, 'avg':avg},
              scoring='lowest dev mean36 subject to paired whole-word latency constraints'))


@torch.inference_mode()
def paired_latency(sv, label, fingerprint, last):
    rank = dist.get_rank()
    base = v3test.model(BASELINE)
    fe = v3test.StreamingFeatureExtractor(cmvn_file=str(MODEL/'am.mvn'), dither=0.)
    tok = tokenizer()
    items = manifest('test')
    from collections import defaultdict
    chosen=[]
    for sub in v3test.LIMITS:
        groups=defaultdict(list)
        for u in items:
            if u['subset']==sub:
                groups[u['speaker_id']].append(u)
        balanced=[group[j] for j in range(max(map(len,groups.values()))) for group in groups.values() if j<len(group)][:200]
        assert len(balanced)==200 and len({u['speaker_id'] for u in balanced})==len(groups)
        chosen.extend((sub,i,u) for i,u in enumerate(balanced))
    shard = chosen[rank::8]
    data = dict(label=label, sha256=fingerprint, baseline_sha256=BASELINE_SHA, gpu=torch.cuda.get_device_name(),
                sample_ids=[u['utterance_id'] for _,_,u in chosen], cells={})
    started = time.monotonic()
    for index,(c,r) in enumerate((c,r) for r in range(3) for c in v3test.TIERS):
        student_mode, base_mode = Lookahead(sv,r), Lookahead(base,r)
        modes = [student_mode, base_mode]
        for m in modes:
            v3test.replay(m,shard[0][2],fe,tok.tokens,c,r)
        rows = []
        for j,(sub,i,u) in enumerate(shard):
            run = {}
            for which in (range(len(modes)) if (j+rank)%2 == 0 else reversed(range(len(modes)))):
                run[which] = v3test.replay(modes[which],u,fe,tok.tokens,c,r)
            rows.append((sub,i,run[0],run[1]))
            if rank == 0 and (j%5 == 0 or j+1 == len(shard)):
                frac = (index+(j+1)/len(shard))/9
                progress('paired_latency',epoch=last,step=(last-FIRST)*UPDATES, C=c,R=r,fraction=frac,
                         phase_eta_seconds=(time.monotonic()-started)*(1/frac-1))
        shards = v3test.gather(rows)
        if rank == 0:
            data['cells'][f'c{c}_r{r}'] = v3test.summarize(shards,'baseline')
            save_json('paired_latency.json',data)
        dist.barrier()


def main():
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group('gloo',timeout=timedelta(minutes=30))
    assert dist.get_world_size()==8
    plan = final_plan(OUT)
    if rank==0:
        average(plan)
    dist.barrier()
    candidate = v3test.model(OUT/'avg.pt')
    score_grid(candidate, 'dev', plan['epoch'], load('average.json')['sha256'], label='avg')
    del candidate
    torch.cuda.empty_cache()
    if rank==0:
        freeze(plan)
    dist.barrier()
    chosen = load('selection.json')
    last = chosen['last_epoch']
    path = OUT/'best_streaming_ctc.pt'
    assert digest(path) == chosen['sha256']
    sv = v3test.model(path)
    items, tok = manifest('test'), tokenizer()
    progress('test_audio', epoch=last, step=(last-FIRST)*UPDATES)
    v3test.audio(sv, items, tok)
    v3test.audio(v3test.model(BASELINE), items, tok, 'baseline_test_audio.json')
    dist.barrier()
    if rank == 0:
        candidate = load('test_wer_and_audio_latency.json')
        initial = load('baseline_test_audio.json')
        assert candidate['utterances'] == initial['utterances'] == 5559
        assert candidate['cells'].keys() == initial['cells'].keys()
        for key, row in candidate['cells'].items():
            base = initial['cells'][key]
            assert (row['utts'], row['words']) == (base['utts'], base['words'])
            row.update(baseline_wer=base['wer'], delta_baseline_pp=row['wer']-base['wer'])
        save_json('test_wer.json', candidate)
    paired_latency(sv,chosen['label'],chosen['sha256'],last)
    if rank==0:
        assert len(load('test_wer.json')['cells'])==36 and len(load('paired_latency.json')['cells'])==9
        recipe = json.loads((ORIGINAL/'recipe.json').read_text())
        label = chosen['label']
        members = load('average.json')['epochs'] if label == 'avg' else [int(label[1:])]
        save_json('recipe.json', dict(recipe, epochs=max(members), winner=label,
                  sha256=chosen['sha256'], teacher_window_ms=350, init_sha256=BASELINE_SHA,
                  stage4='lexical confusion distillation with full-grid selection',
                  member_epochs=members, schedule={k:v for k,v in load('schedule.json').items()
                                                  if int(k) <= max(members)},
                  recommended=chosen['recommended']))
        progress('scored',epoch=last,step=(last-FIRST)*UPDATES)
    dist.destroy_process_group()


if __name__=='__main__':
    main()
