"""Full v3 reference WER grid and v3 public single-stream waveform replay."""
import json
import os
import time
from collections import Counter
from datetime import timedelta
from statistics import mean

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from arm import OUT, ORIGINAL, FIRST, EPOCHS, UPDATES, TOTAL, E32_SHA, E32, save_json, progress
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
def score_grid(sv, split, epoch, fingerprint, pace=None):
    rank = dist.get_rank()
    dev = split == 'dev'
    limits = SUBSETS if dev else v3test.LIMITS
    phase = 'dev' if dev else 'test_wer'
    step = (epoch-FIRST)*UPDATES if dev else TOTAL
    fields = dict(epoch=epoch if dev else FIRST+EPOCHS, step=step, seconds_per_step=pace)
    progress(phase, **fields)
    started = time.monotonic()
    old_training = sv.model.training
    sv.eval()
    fe = L.StreamingFrontend(str(MODEL/'am.mvn'), dither=0.)
    assert fe.backend == 'funasr_wavfrontend'
    tok = tokenizer()
    all_items = manifest(split)
    by_id={u['utterance_id']:u for u in all_items}
    timing={}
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
        delays=[]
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
                    if dev and (c,r)==(5,0):
                        item=by_id[b['utt_ids'][idx]]
                        ns=item['num_samples']
                        times=[min(ns,880+960*(c-1+c*(j//c)))/16 for j in range(t)]
                        delays.extend(v3test.matches(seq[:t],times,ns/16,item,tok.tokens).values())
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
            parts=[None]*dist.get_world_size()
            dist.all_gather_object(parts,np.asarray(delays,dtype=np.float32))
            if rank==0:
                data=np.concatenate(parts,axis=0)
                timing[subset]=dict(last=v3test.percent(data[:,0]),word=v3test.percent(data[:,1]))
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
            if epoch == FIRST:
                historical = json.loads((ORIGINAL/'e32_full.json').read_text())['cells']
                result['historical_e32_mean18'] = mean18(historical)
                result['historical_error_deltas'] = {k:v['errors']-historical[k]['errors'] for k,v in cells.items()}
        name = f'dev_e{epoch}.json' if dev else 'test_wer.json'
        save_json(name, result)
    dist.barrier()
    sv.train(old_training)


def freeze():
    scores = {epoch:load(f'dev_e{epoch}.json') for epoch in range(FIRST,FIRST+EPOCHS+1)}
    def ok(e):
        base=scores[FIRST]['audio_c5_r0']
        return all(scores[e]['audio_c5_r0'][sub]['word'][q] <= base[sub]['word'][q]+10
                   for sub in base for q in ['p50','p90'])
    eligible=[e for e in scores if ok(e)]
    epoch = min(eligible, key=lambda e:(mean18(scores[e]['cells']),e))
    path = E32 if epoch == FIRST else OUT/f'e{epoch}.pt'
    fingerprint = digest(path)
    assert scores[epoch]['sha256'] == fingerprint and scores[FIRST]['sha256'] == E32_SHA
    # Store an independent export even when the baseline wins.
    import shutil
    tmp = OUT/'best_streaming_ctc.tmp'
    export_source = OUT/'e32_archive'/'best_streaming_ctc.pt' if epoch == FIRST else path
    shutil.copyfile(export_source,tmp)
    exported_hash = digest(tmp)
    assert exported_hash == digest(export_source)
    tmp.replace(OUT/'best_streaming_ctc.pt')
    save_json('selection.json',dict(epoch=epoch,sha256=exported_hash,source_sha256=fingerprint,
              mean18={k:v['mean18'] for k,v in scores.items()}, eligible=eligible,scoring='min dev mean18 with c5r0 word audio p50 and p90 within +10ms of e32 on each split; earliest tie'))


@torch.inference_mode()
def paired_latency(sv, epoch, fingerprint):
    rank = dist.get_rank()
    same = epoch == FIRST
    base = sv if same else v3test.model(E32, baseline=True)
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
    data = dict(epoch=epoch, sha256=fingerprint, e32_sha256=E32_SHA, gpu=torch.cuda.get_device_name(),
                sample_ids=[u['utterance_id'] for _,_,u in chosen], cells={})
    started = time.monotonic()
    for index,(c,r) in enumerate((c,r) for r in range(3) for c in v3test.TIERS):
        student_mode, base_mode = Lookahead(sv,r), Lookahead(base,r)
        modes = [student_mode] if same else [student_mode, base_mode]
        for m in modes:
            v3test.replay(m,shard[0][2],fe,tok.tokens,c,r)
        rows = []
        for j,(sub,i,u) in enumerate(shard):
            run = {}
            for which in (range(len(modes)) if (j+rank)%2 == 0 else reversed(range(len(modes)))):
                run[which] = v3test.replay(modes[which],u,fe,tok.tokens,c,r)
            rows.append((sub,i,run[0],run[0] if same else run[1]))
            if rank == 0 and (j%5 == 0 or j+1 == len(shard)):
                frac = (index+(j+1)/len(shard))/9
                progress('paired_latency',epoch=FIRST+EPOCHS,step=TOTAL, C=c,R=r,fraction=frac,
                         phase_eta_seconds=(time.monotonic()-started)*(1/frac-1))
        shards = v3test.gather(rows)
        if rank == 0:
            data['cells'][f'c{c}_r{r}'] = v3test.summarize(shards,'e32')
            save_json('paired_latency.json',data)
        dist.barrier()


def main():
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group('gloo',timeout=timedelta(minutes=30))
    assert dist.get_world_size()==8
    if rank==0:
        freeze()
    dist.barrier()
    chosen = load('selection.json')
    path = OUT/'best_streaming_ctc.pt'
    assert digest(path) == chosen['sha256']
    sv = v3test.model(path)
    items, tok = manifest('test'), tokenizer()
    progress('test_audio', epoch=FIRST+EPOCHS, step=TOTAL)
    v3test.audio(sv, items, tok)
    if chosen['epoch'] != FIRST:
        v3test.audio(v3test.model(E32, baseline=True), items, tok, 'e32_test_audio.json')
    elif rank == 0:
        save_json('e32_test_audio.json', load('test_wer_and_audio_latency.json'))
    dist.barrier()
    if rank == 0:
        candidate = load('test_wer_and_audio_latency.json')
        initial = load('e32_test_audio.json')
        assert candidate['utterances'] == initial['utterances'] == 5559
        assert candidate['cells'].keys() == initial['cells'].keys()
        for key, row in candidate['cells'].items():
            base = initial['cells'][key]
            assert (row['utts'], row['words']) == (base['utts'], base['words'])
            row.update(e32_wer=base['wer'], delta_e32_pp=row['wer']-base['wer'])
        save_json('test_wer.json', candidate)
    paired_latency(sv,chosen['epoch'],chosen['sha256'])
    if rank==0:
        assert len(load('test_wer.json')['cells'])==36 and len(load('paired_latency.json')['cells'])==9
        recipe = json.loads((ORIGINAL/'training_recipe.json').read_text())
        save_json('recipe.json', dict(recipe, epochs=chosen['epoch'], winner=f"e{chosen['epoch']}",
                  sha256=chosen['sha256'], teacher_window_ms=350, init_sha256=E32_SHA,
                  stage3='e33-36 reference distillation and first-emission risk; see config.json',
                  alpha=load('calibration.json')['alpha'], beta=load('calibration.json')['beta']))
        progress('verified',epoch=FIRST+EPOCHS,step=TOTAL)
    dist.destroy_process_group()


if __name__=='__main__':
    main()
