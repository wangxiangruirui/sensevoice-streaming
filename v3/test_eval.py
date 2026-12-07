"""Frozen Test benchmark. Run 'audio' and 'wall' as separate eight-rank jobs."""
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from v3_model import L, MODEL, PROJECT, ROOT, LocalZero, Lookahead, SEED, digest, load_offline
from v3_data import worker_init_fn
from polish_config import BASE, POLISH, E24, E24_SHA, STEPS, OUT as POLISH_OUT
sys.path.extend([str(ROOT/'data'),str(ROOT/'eval'),str(ROOT/'temp/one_off_scripts')])
from svstream.features import StreamingFeatureExtractor
from audit_latency import _word_spans
from v2_latency_eval import align

OUT = Path(os.environ['V3_RESULTS'])
if POLISH:
    assert OUT.resolve() == POLISH_OUT
LIMITS = {'test-clean':(2620,52576,3.216),'test-other':(2939,52343,7.269)}
TIERS = (5,11,16)
# Published online greedy baselines, chunk-attention-v2/REPORT.md.
HISTORY = {'v1':{5:(7.089,16.816),11:(5.175,12.571),16:(4.981,11.791)},
           'v2':{5:(5.474,13.478),6:(5.042,12.208),11:(4.221,10.051),16:(3.882,9.455)}}


def save(name,data):
    path=OUT/name
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)


def model(path,baseline=False):
    sv=load_offline()
    weights=torch.load(path,map_location='cpu',mmap=True,weights_only=not baseline)
    sv.model.load_state_dict(weights['model'] if baseline else weights,strict=True)
    return sv.to('cuda').eval()


def matches(ids,times,eos,item,tokens):
    pieces=[]
    stamps=[]
    prev=None
    for tid,ts in zip(ids,times,strict=True):
        if tid!=prev and tid not in (0,1,2):
            pieces.append(tokens[tid])
            stamps.append(ts)
        prev=tid
    hyp=[]
    values=[]
    for word,indices in _word_spans(pieces):
        last=indices[-1]
        for w in L.normalize_hyp(word):
            hyp.append(w)
            values.append((stamps[last],stamps[last+1] if last+1<len(stamps) else eos))
    ref=[]
    ends=[]
    for word,_,end in item['words']:
        for w in L.normalize_hyp(word):
            ref.append(w)
            ends.append(end)
    pairs=enumerate(range(len(ref))) if ref==hyp else (
        (i,j) for i,j,k in align(ref,hyp)['pairs'] if k=='match')
    return {i:(values[j][0]-ends[i],values[j][1]-ends[i]) for i,j in pairs}


def percent(values):
    return dict(n=len(values),p50=float(np.median(values)),p90=float(np.percentile(values,90)))


def gather(obj):
    shards=[None]*8 if dist.get_rank()==0 else None
    dist.gather_object(obj,shards,dst=0)
    return shards


def audio(sv,items,tokenizer,filename='test_wer_and_audio_latency.json'):
    modes=(LocalZero(sv),Lookahead(sv,1),Lookahead(sv,2))
    counts=Counter()
    delays=defaultdict(list)
    by_id={u['utterance_id']:u for u in items}
    fe=L.StreamingFrontend(str(MODEL/'am.mvn'),dither=0.)
    for sub in LIMITS:
        rows=[dict(utt_id=u['utterance_id'],subset=sub,audio=u['audio_path'],transcript=u['transcript'],
                   num_samples=u['num_samples'],words=[]) for u in items if u['subset']==sub]
        ds=L.LibriSpeechStreamDataset(rows,tokenizer,fe,[5],seed=SEED,fixed_tier=5)
        order=list(L.BucketBatchSampler([it['t_est'] for it in ds.items],8,SEED,0))
        loader=DataLoader(ds,batch_sampler=order[dist.get_rank()::8],num_workers=2,
                          collate_fn=L.collate_stream,worker_init_fn=worker_init_fn)
        for batch in loader:
            feats=batch['feats'].cuda()
            lens=batch['feat_lens'].cuda()
            ns=lens.tolist()
            for c in (5,6,7,9,11,16):
                blocks=torch.nn.utils.rnn.pad_sequence([torch.tensor(L.block_lengths(n,c)) for n in ns],batch_first=True).cuda()
                for r,mode in enumerate(modes):
                    pred=mode.forward_reference(feats,lens,blocks,torch.full_like(lens,c)).ctc_logits.argmax(-1).cpu().tolist()
                    key=f'{sub}_c{c}_r{r}'
                    for uid,frames,n in zip(batch['utt_ids'],pred,ns):
                        item=by_id[uid]
                        ids=frames[:n]
                        hyp=L.normalize_hyp(tokenizer.decode(L.greedy_decode(ids)))
                        ref=L.normalize_hyp(L.norm_text(item['transcript']))
                        e,w=L.words_wer(ref,hyp)
                        counts[key,'errors']+=e
                        counts[key,'words']+=w
                        counts[key,'utts']+=1
                        if c in TIERS:
                            total=item['num_samples']
                            times=[min(total,880+960*(c+r-1+c*(j//c)))/16 for j in range(n)]
                            delays[key].extend(matches(ids,times,total/16,item,tokenizer.tokens).values())
    shards=gather((counts,{k:np.array(v) for k,v in delays.items()}))
    if shards:
        cells={}
        for s,(sub,(n,w,offline)) in enumerate(LIMITS.items()):
            for c in (5,6,7,9,11,16):
                for r in range(3):
                    k=f'{sub}_c{c}_r{r}'
                    row={m:sum(sh[0][k,m] for sh in shards) for m in ('utts','errors','words')}
                    assert (row['utts'],row['words'])==(n,w),(k,row)
                    wer=100*row['errors']/w
                    row.update(wer=wer,offline=offline,ratio=wer/offline,delta_pp=wer-offline,
                               within_20pct=wer<=1.2*offline,within_10_to_20pct=1.1<=wer/offline<=1.2)
                    row['history']={name:dict(wer=tab[c][s],delta_pp=wer-tab[c][s]) for name,tab in HISTORY.items() if r==0 and c in tab}
                    if c in TIERS:
                        v=np.concatenate([sh[1][k] for sh in shards])
                        row.update(last_piece_audio_ms=percent(v[:,0]),complete_word_audio_ms=percent(v[:,1]))
                    cells[k]=row
        save(filename,dict(cells=cells,utterances=5559))


def replay(mode,item,fe,tokens,c,r):
    wave,sr=sf.read(item['audio_path'],dtype='float32')
    assert sr==16000 and len(wave)==item['num_samples']
    state=mode.init_state(1,tier_frames=c,max_tier_frames=16,device='cuda')
    fs=fe.new_state()
    pos=0
    boundary=880+960*(c+r-1)
    finish=work=0.
    ids,times,delay=[],[],[]
    while pos<len(wave):
        end=min(len(wave),boundary)
        final=end==len(wave)
        tic=time.perf_counter()
        x,_,fs=fe.push(wave[pos:end],final,fs)
        frames=mode.forward_online(torch.from_numpy(x).cuda()[None],state,is_final=final).ctc_logits
        seq=frames.argmax(-1).cpu().tolist()[0]
        elapsed=(time.perf_counter()-tic)*1000
        work+=elapsed
        finish=max(end/16,finish)+elapsed
        delay.append(finish-end/16)
        ids.extend(seq)
        times.extend([finish]*len(seq))
        boundary+=960*c
        pos=end
    return matches(ids,times,finish,item,tokens),delay,work,len(wave)/16


def summarize(shards, baseline='v2', reference_index=3):
    rows=[row for shard in shards for row in shard]
    results={}
    for sub in LIMITS:
        for cut in (20,200):
            picked=[v for v in rows if v[0]==sub and v[1]<cut]
            assert len(picked)==cut
            out={}
            for index,name in ((2,'student'),(reference_index,baseline)):
                matched=[v[index][0][i] for v in picked for i in v[2][0].keys() & v[reference_index][0].keys()]
                delays=[d for v in picked for d in v[index][1]]
                rtf=sum(v[index][2] for v in picked)/sum(v[index][3] for v in picked)
                a=np.asarray(matched)
                out[name]=dict(last_piece_ms=percent(a[:,0]),complete_word_ms=percent(a[:,1]),
                               block_finish_delay_ms=percent(delays),rtf=rtf,rts=1/rtf)
            results[f'{sub}_{cut}']=out
    return results


def report(cells,wall):
    assert len(cells['cells'])==36 and len(wall['cells'])==9
    selection=json.loads((OUT/'selection.json').read_text())
    assert selection['sha256']==digest(OUT/'best_streaming_ctc.pt')
    target={'in_10_to_20pct':sum(v['within_10_to_20pct'] for v in cells['cells'].values()),
            'at_most_20pct':sum(v['within_20pct'] for v in cells['cells'].values()),'cells':36}
    data=dict(epochs=32 if POLISH else 24,global_step=STEPS if POLISH else 52728,selection=selection,wer_audio=cells,wallclock=wall,
              target_counts=target)
    if POLISH:
        data['wallclock_gpu'] = torch.cuda.get_device_name()
        data['comparison_audio'] = {
            'e24': json.loads((BASE/'test_wer_and_audio_latency.json').read_text()),
            'v2': json.loads((OUT/'v2_test_audio.json').read_text())}
    save('final_summary.json',data)
    lines=['# 流式 CTC 全量 Test 验收','',f"覆盖 5,559 句，36 个 WER 格；单流完成 {len(wall['cells'])} 个 C/R 配置。",'',
           '| 子集与配置 | 错误词 / 总词 | WER % | 离线倍数 | 差值（百分点） | 末子词音频 P50/P90 ms | 整词音频 P50/P90 ms | v1/v2 同档 WER % |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    def pair(d):
        return f"{d['p50']:.1f}/{d['p90']:.1f}" if d else '—'
    lines[2:2]=[f"冻结模型 {selection['winner']}，SHA-256 为 `{selection['sha256']}`。",
                 f"相对离线 WER 增幅在 10% 至 20% 的配置有 {target['in_10_to_20pct']}/36 格，增幅至多 20% 的配置有 {target['at_most_20pct']}/36 格。",'']
    for k,v in cells['cells'].items():
        hist='/'.join(str(v['history'].get(n,{}).get('wer','—')) for n in ('v1','v2'))
        lines.append(f"| {k} | {v['errors']}/{v['words']} | {v['wer']:.3f} | {v['ratio']:.3f} | {v['delta_pp']:+.3f} | {pair(v.get('last_piece_audio_ms'))} | {pair(v.get('complete_word_audio_ms'))} | {hist} |")
    lines+=['','| 配置 | 子集与样本数 | 模型 | 配对词数 | 末子词 P50/P90 ms | 整词 P50/P90 ms | 块完成 P50/P90 ms | RTF / RTS |','|---|---|---|---:|---:|---:|---:|---:|']
    wall_tables = {'v2': wall['cells']}
    if POLISH:
        wall_tables['e24'] = wall['paired_e24']
    for baseline, table in wall_tables.items():
        for cfg,groups in table.items():
            for group,models in groups.items():
                for name,m in models.items():
                    lines.append(f"| {cfg} | {group} | {name}（配对 {baseline}） | {m['last_piece_ms']['n']} | {pair(m['last_piece_ms'])} | {pair(m['complete_word_ms'])} | {pair(m['block_finish_delay_ms'])} | {m['rtf']:.4f}/{m['rts']:.2f} |")
    if POLISH:
        lines += ['', f"单流测试使用 {data['wallclock_gpu']}，精修模型分别与 v2、E24 按共同正确词配对。", '',
                  '| 配置 | 参考模型 | 参考 WER % | 精修 WER 差（百分点） | 参考末子词 P50/P90 ms | 参考整词 P50/P90 ms |',
                  '|---|---|---:|---:|---:|---:|']
        for k, row in cells['cells'].items():
            for name, baseline in data['comparison_audio'].items():
                b = baseline['cells'][k]
                assert (b['utts'], b['words']) == (row['utts'], row['words'])
                lines.append(f"| {k} | {name} | {b['wer']:.3f} | {row['wer']-b['wer']:+.3f} | "
                             f"{pair(b.get('last_piece_audio_ms'))} | {pair(b.get('complete_word_audio_ms'))} |")
    report_name = 'FINAL_V3_POLISH_REPORT.md' if POLISH else 'FINAL_V3_REPORT.md'
    (OUT/report_name).write_text('\n'.join(lines)+'\n')


def wall(sv,items,tok):
    base=model(ROOT/'train/runs/dynamic_selected/best.pt',True)
    models = [sv, base]
    if POLISH:
        assert digest(E24) == E24_SHA
        models.append(model(E24))
    fe=StreamingFeatureExtractor(cmvn_file=str(MODEL/'am.mvn'),dither=0.)
    chosen=[]
    for sub in LIMITS:
        rows=[x for x in items if x['subset']==sub]
        chosen.extend((sub,i,u) for i,u in enumerate(rows[:200]))
    shard=chosen[dist.get_rank()::8]
    data=dict(cells={},sample_ids=[u['utterance_id'] for _,_,u in chosen])
    for r in range(3):
        for c in TIERS:
            modes=[Lookahead(m,r) for m in models]
            for m in modes:
                replay(m,shard[0][2],fe,tok.tokens,c,r)
            rows=[]
            for sub,i,u in shard:
                rows.append((sub,i,*(replay(m,u,fe,tok.tokens,c,r) for m in modes)))
            shards=gather(rows)
            if shards:
                data['cells'][f'c{c}_r{r}']=summarize(shards)
                if POLISH:
                    data.setdefault('paired_e24', {})[f'c{c}_r{r}'] = summarize(shards, 'e24', 4)
                save('test_wallclock_latency.json',data)
                if len(data['cells'])==9:
                    report(json.loads((OUT/'test_wer_and_audio_latency.json').read_text()),data)
            dist.barrier()


@torch.no_grad()
def main():
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('gloo')
    assert dist.get_world_size()==8
    torch.backends.cuda.matmul.allow_tf32=False
    items=[json.loads(line) for line in (PROJECT/'data/manifest_test.jsonl').open()]
    tok=L.SpTokenizer(str(MODEL/'chn_jpn_yue_eng_ko_spectok.bpe.model'),str(MODEL/'tokens.json'))
    if POLISH and sys.argv[1] == 'v2_audio':
        audio(model(ROOT/'train/runs/dynamic_selected/best.pt', True), items, tok, 'v2_test_audio.json')
    else:
        sv=model(OUT/'best_streaming_ctc.pt')
        (audio if sys.argv[1]=='audio' else wall)(sv,items,tok)
    dist.destroy_process_group()


if __name__=='__main__':
    main()
