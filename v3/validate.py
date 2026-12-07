"""Frontend identity, mask propagation, offline initialization and parity."""
import json
from unittest.mock import patch
from polish_config import POLISH, E24_SHA

import torch
from torch.nn import functional as F
from v3_data import apply_lfr, dataset, read_wave, spec_mask
from v3_model import L, LocalZero, Lookahead, MODEL, MODEL_SHA, digest, load_initial, write_json


def front_double(ds):
    # Production FunASR explicitly casts LFR/CMVN results to float32. Replace
    # those two casts only for this diagnostic, using the same splice mapping.
    import funasr.frontends.wav_frontend as wf

    def splice(x, m, stride):
        assert x.dtype == torch.float64
        centers = torch.arange(0,len(x),stride)[:,None]
        indices = centers + torch.arange(m) - (m-1)//2
        return x[indices.clamp(0,len(x)-1)].reshape(len(centers),-1)

    def normalize(x, cmvn):
        assert x.dtype == torch.float64
        return (x + cmvn[0].double()) * cmvn[1].double()

    old_dtype = torch.get_default_dtype()
    peak = 0.
    try:
        torch.set_default_dtype(torch.float64)
        with patch.object(wf,"apply_lfr",splice), patch.object(wf,"apply_cmvn",normalize):
            for item in ds.items:
                wav = read_wave(item).double()[None]
                n = torch.tensor([wav.size(1)])
                expected, expected_len = ds.frontend(wav,n)
                mel, ml = ds.frontend.forward_fbank(wav,n)
                actual, actual_len = ds.frontend.forward_lfr_cmvn(mel,ml)
                assert expected.dtype == mel.dtype == actual.dtype == torch.float64
                assert torch.equal(expected_len,actual_len)
                peak = max(peak,(expected-actual).abs().max().item())
    finally:
        torch.set_default_dtype(old_dtype)
    assert peak < 1e-10
    return peak


def front():
    ds = dataset(0, 12)
    ds.augment = False
    count = 0
    deltas = []
    for i, item in enumerate(ds.items):
        wav = read_wave(item)
        n = torch.tensor([len(wav)])
        raw, length = ds.frontend.forward_fbank(wav[None], n)
        original, _ = ds.frontend(wav[None], n)
        split = ds[i]["feats"]
        deltas.append(float((original[0]-split).abs().max()))
        assert torch.equal(original[0], split)
        if POLISH:
            stats = ds[i]["stats"]
            assert (stats["requested"], stats["actual"], stats["covered"]) == (10, 10, 0)
            continue
        shift = ds.frontend.cmvn[0]
        assert torch.equal(shift, shift[:80].repeat(7))
        masked, mask = spec_mask(raw[0], shift, ds.rng(item,"mask"))
        stacked_mask = apply_lfr(mask.float(),7,6).bool()
        output, _ = ds.frontend.forward_lfr_cmvn(masked[None], length)
        assert stacked_mask.any() and (output[0][stacked_mask] == 0).all()
        count += int(stacked_mask.sum())
    if POLISH:
        write_json("frontend", dict(utterances=len(ds), identity_max=max(deltas),
                                    split_fp64_max=front_double(ds), augment=False))
        return ds
    wav = read_wave(ds.items[0])
    restored, speed = ds.perturb(wav, 11, L.est_feat_frames(len(wav)))
    assert speed == 10 and torch.equal(wav, restored)
    ds.augment = True
    assert torch.equal(ds[0]["feats"], ds[0]["feats"])
    write_json("frontend",dict(utterances=len(ds),identity_max=max(deltas),masked_exact_zero=count,
                               split_fp64_max=front_double(ds),forced_ctc_fallback=True,deterministic=True))
    return ds


def double_norm(module, x):
    assert x.dtype == module.weight.dtype == module.bias.dtype == torch.float64
    return F.layer_norm(x, module.normalized_shape, module.weight, module.bias, module.eps)


def compare(sv, feats, lengths, tiers, right, true_double):
    local = LocalZero(sv) if right == 0 else Lookahead(sv,right)
    oracle = sv if right == 0 else Lookahead(sv, right)
    lens = torch.tensor(lengths,device=feats.device)
    blocks = torch.nn.utils.rnn.pad_sequence([torch.tensor(L.block_lengths(n,c)) for n,c in
                                              zip(lengths,tiers)],batch_first=True).to(feats.device)
    args = (lens,blocks,torch.tensor(tiers,device=feats.device))
    ref = local.forward_reference(feats,*args,return_main_hidden=True)
    dense = oracle.forward_reference(feats,*args,return_main_hidden=True)
    pad = feats.clone()
    for i,n in enumerate(lengths):
        pad[i,n:] = 100.
    other = local.forward_reference(pad,*args,return_main_hidden=True)
    assert torch.equal(ref.out_lens,lens)
    differences = dict(main_hidden=0.,hidden=0.,ctc_logits=0.)
    for i,(n,c) in enumerate(zip(lengths,tiers)):
        state = oracle.init_state(batch_size=1,tier_frames=c,max_tier_frames=16,
                                  device=feats.device,dtype=feats.dtype)
        parts = []
        # The frozen R=0 online API accepts committed blocks. R=1 has its own
        # packet buffer, so it also accepts input fragmented across boundaries.
        packet = c if right == 0 else 7
        for j in range(0,n,packet):
            parts.append(oracle.forward_online(feats[i:i+1,j:min(j+packet,n)],state,is_final=j+packet>=n))
        assert state.n_frames == n and state.finished and state.cache_frames == 0
        for key in differences:
            actual = getattr(ref,key)[i,:n]
            assert torch.equal(actual,getattr(other,key)[i,:n])
            outputs = [getattr(p,key) for p in parts if p.out_lens.item()]
            online = torch.cat(outputs,1)[0]
            for expected in (online,getattr(dense,key)[i,:n]):
                error = (actual-expected).abs().max().item()
                differences[key] = max(differences[key],error)
                if true_double:
                    assert error < 1e-10,(key,right,error)
                elif key == "ctc_logits":
                    assert torch.equal(actual.argmax(-1),expected.argmax(-1))
    return differences


def validate():
    assert digest(MODEL/'model.pt')==MODEL_SHA
    ds = front()
    sv = load_initial()
    state = sv.model.state_dict()
    assert len(state)==916 and sum(t.numel() for t in state.values())==233990207
    sv.to('cuda',dtype=torch.float64).eval()
    ds.augment = False
    feats = torch.stack([ds[i]['feats'][:48] for i in (0,1)]).cuda().double()
    norms = [m for m in sv.model.modules() if isinstance(m,torch.nn.LayerNorm)]
    assert len(norms)==142 and len({type(m) for m in norms})==1
    with patch.object(type(norms[0]),'forward',double_norm), torch.no_grad():
        parity = {r:compare(sv,feats,[34,48],[5,16],r,True) for r in (0,1,2)}
    write_json('parity',parity)
    write_json('initialization',dict(sha256=E24_SHA if POLISH else MODEL_SHA,tensors=916,parameters=233990207))
