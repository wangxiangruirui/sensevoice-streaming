"""Independent raw-wave online WER, batching identical valid-frame plans only."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import inspect
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf
import torch


def digest(path):
    with Path(path).open('rb') as fh:
        return hashlib.file_digest(fh, 'sha256').hexdigest()


def frame_count(samples, final):
    if final:
        mel = max(0, 1 + (samples - 400) // 160)
        return (mel + 5) // 6
    return max(0, 1 + (samples - 880) // 960)


def plan(utt, packet):
    nb = math.ceil(utt.num_samples / packet)
    before = frame_count((nb - 1) * packet, False)
    return nb, frame_count(utt.num_samples, True) - before


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--sha256', required=True)
    ap.add_argument('--tier-ms', type=int, required=True)
    ap.add_argument('--subset', choices=['test-clean', 'test-other'], required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--batch-size', type=int, default=24)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    root = args.root.resolve()
    original = root.parents[1]
    sys.path[:0] = [str(root / 'model'), str(root / 'data'), str(root / 'train'), str(original / 'eval')]
    from streaming_sensevoice import load_streaming_sensevoice
    from svstream.features import StreamingFeatureExtractor
    from svstream import manifest
    from sv_stream_lib import SpTokenizer
    from lib import textnorm, wer

    assert args.tier_ms in (300, 360, 660, 960)
    tier = args.tier_ms // 60
    packet = args.tier_ms * 16
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    ckpath = args.checkpoint.resolve()
    stat = ckpath.stat()
    assert digest(ckpath) == args.sha256, 'checkpoint fingerprint changed'
    ck = torch.load(ckpath, map_location='cpu', mmap=True, weights_only=False)
    cfg = ck['config']
    assert ck['global_step'] == 26364
    assert cfg['model']['attention_mode'] == 'block_bidirectional'
    assert cfg['model']['history_multiplier'] == 3
    model_dir = Path(cfg['model_dir'])
    sv = load_streaming_sensevoice(str(model_dir), device='cpu', pos_offset=4,
                                  attention_mode='block_bidirectional', history_multiplier=3,
                                  verbose=False)
    sv.model.load_state_dict(ck['model'], strict=True)
    sv.model.to('cuda').eval()
    del ck
    assert (stat.st_ino, stat.st_size, stat.st_mtime_ns) == (ckpath.stat().st_ino, ckpath.stat().st_size, ckpath.stat().st_mtime_ns)
    tok = SpTokenizer(str(model_dir / 'chn_jpn_yue_eng_ko_spectok.bpe.model'), str(model_dir / 'tokens.json'))
    fe = StreamingFeatureExtractor(cmvn_file=str(model_dir / 'am.mvn'), dither=0.0)
    manifest_path = root / 'data' / 'manifest_test.jsonl'
    utterances = [u for u in manifest.read_manifest_jsonl(str(manifest_path)) if u.subset == args.subset]
    assert len(utterances) == {'test-clean': 2620, 'test-other': 2939}[args.subset]
    ids = [u.utterance_id for u in utterances]
    assert len(set(ids)) == len(ids)
    groups = defaultdict(list)
    for utt in utterances:
        groups[plan(utt, packet)].append(utt)

    def infer(batch):
        waves = []
        for utt in batch:
            wave, sr = sf.read(utt.audio_path, dtype='float32')
            assert sr == 16000 and wave.ndim == 1 and len(wave) == utt.num_samples
            waves.append(wave)
        nblocks, final_n = plan(batch[0], packet)
        assert all(plan(u, packet) == (nblocks, final_n) for u in batch)
        fst = [fe.new_state() for _ in batch]
        state = sv.init_state(batch_size=len(batch), tier_frames=tier, max_tier_frames=16,
                              device='cuda', attention_mode='block_bidirectional', history_multiplier=3)
        raw_ids = [[] for _ in batch]
        counts = []
        zero_tails = 0
        for ib in range(nblocks):
            final = ib == nblocks - 1
            inputs = []
            lens = []
            for j, wave in enumerate(waves):
                start = ib * packet
                end = min(start + packet, len(wave))
                feat, n, fst[j] = fe.push(wave[start:end], final, fst[j])
                expected = frame_count(end, final) - frame_count(start, False)
                assert n == expected and feat.shape == (n, 560), (batch[j].utterance_id, ib, n, expected)
                inputs.append(feat)
                lens.append(n)
            assert len(set(lens)) == 1, 'batch would require padding'
            n = lens[0]
            counts.append(n)
            x = torch.from_numpy(np.stack(inputs)).to('cuda')
            out = sv.forward_online(x, state, is_final=final, tier_frames=tier)
            assert out.out_lens.tolist() == [n] * len(batch)
            assert out.ctc_logits.shape == (len(batch), n, len(tok.tokens))
            assert state.n_frames == sum(counts) and state.finished == final
            now = out.ctc_logits.argmax(-1).cpu().tolist()
            for j, line in enumerate(now):
                raw_ids[j].extend(line)
            if final and n == 0:
                zero_tails += len(batch)
        assert state.finished and all(s.closed for s in fst)
        assert all(len(seq) == frame_count(len(w), True) for seq, w in zip(raw_ids, waves))
        result = []
        for utt, frames in zip(batch, raw_ids):
            collapsed = []
            previous = None
            for idx in frames:
                if idx != previous and idx != 0:
                    collapsed.append(idx)
                previous = idx
            text = tok.decode(collapsed)
            ref = textnorm.normalize(utt.transcript)
            hyp = textnorm.normalize(text)
            score = wer.wer_stats(ref, hyp)
            score.pop('ops')
            result.append(dict(utterance_id=utt.utterance_id, subset=utt.subset,
                               reference=utt.transcript, hypothesis=text,
                               reference_normalized=ref, hypothesis_normalized=hyp,
                               frame_argmax=frames, token_ids=collapsed, block_frames=counts,
                               num_samples=utt.num_samples, scores=score))
        return result, zero_tails

    with torch.inference_mode():
        # Most-populated schedule provides a real padded-free batch comparison.
        smoke_group = max(groups.values(), key=len)[:min(8 if args.smoke else 2, args.batch_size)]
        torch.cuda.synchronize()
        then = time.perf_counter()
        batched, _ = infer(smoke_group)
        torch.cuda.synchronize()
        batch_s = time.perf_counter() - then
        parity = []
        for utt, b in zip(smoke_group, batched):
            single, _ = infer([utt])
            s = single[0]
            parity.append(dict(id=utt.utterance_id, frames=len(s['frame_argmax']),
                               argmax_different=sum(a != z for a, z in zip(s['frame_argmax'], b['frame_argmax'])),
                               token_equal=s['token_ids'] == b['token_ids'],
                               hypothesis_equal=s['hypothesis'] == b['hypothesis']))
            assert s['token_ids'] == b['token_ids'] and s['hypothesis'] == b['hypothesis'], parity[-1]
        n_calls = sum(math.ceil(len(v) / args.batch_size) * k[0] for k, v in groups.items())
        meta = dict(checkpoint=str(ckpath), checkpoint_sha256=args.sha256,
                    global_step=26364, attention_mode='block_bidirectional', history_multiplier=3,
                    tier_ms=args.tier_ms, subset=args.subset, dtype='float32', batch_size=args.batch_size,
                    device=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                    model_source=inspect.getfile(type(sv)), model_source_sha256=digest(inspect.getfile(type(sv))),
                    manifest_sha256=digest(manifest_path), script_sha256=digest(__file__),
                    expected_utterances=len(utterances), group_count=len(groups), expected_online_calls=n_calls,
                    smoke_batch_size=len(smoke_group), smoke_blocks=len(batched[0]['block_frames']),
                    smoke_batch_seconds=batch_s, smoke_parity=parity,
                    method='raw wave packets -> svstream features -> public forward_online, no input padding; post-concatenation CTC collapse across all blocks; no reference forward',
                    runtime_note='batched throughput, unsuitable for single-stream latency')
        (args.out / 'metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf8')
        print(json.dumps({'event': 'smoke', **meta}), flush=True)
        if args.smoke:
            (args.out / 'smoke_predictions.json').write_text(json.dumps(batched, indent=2), encoding='utf8')
            return
        path = args.out / 'predictions.jsonl'
        finished = {}
        if path.exists():
            for line in path.read_text(encoding='utf8').splitlines():
                row = json.loads(line)
                key = row['utterance_id']
                assert key not in finished, 'duplicate partial ID'
                finished[key] = row
        assert set(finished) <= set(ids)
        wall = time.perf_counter()
        zeros = 0
        with path.open('a', encoding='utf8') as output:
            for gkey in sorted(groups):
                group = [u for u in groups[gkey] if u.utterance_id not in finished]
                for start in range(0, len(group), args.batch_size):
                    rows, z = infer(group[start:start + args.batch_size])
                    zeros += z
                    for row in rows:
                        output.write(json.dumps(row, ensure_ascii=False) + '\n')
                        finished[row['utterance_id']] = row
                    output.flush()
                print(json.dumps({'event':'progress', 'done':len(finished),'total':len(ids),
                                  'seconds':round(time.perf_counter()-wall,1)}), flush=True)
        assert set(finished) == set(ids)
        sums = {k: sum(row['scores'][k] for row in finished.values())
                for k in ('ref_len','hyp_len','errors','sub','ins','del','n_match')}
        sums['wer_percent'] = 100 * sums['errors'] / sums['ref_len']
        assert sums['ref_len'] == {'test-clean':52576, 'test-other':52343}[args.subset]
        report = dict(status='completed', **meta, counts=sums, utterances=len(finished),
                      wall_s=time.perf_counter()-wall, zero_frame_final_records=zeros,
                      predictions_sha256=digest(path))
        (args.out / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf8')
        print(json.dumps({'event':'completed', **report}), flush=True)


if __name__ == '__main__':
    main()
