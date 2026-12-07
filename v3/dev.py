"""Unaugmented LibriSpeech dev scoring. Each rank owns disjoint original batches."""
import hashlib
import json
import os
import random
from collections import Counter

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from v3_model import L, MODEL, PROJECT, LocalZero, Lookahead, SEED, UPDATES, load_offline, result_dir, write_json
from v3_data import worker_init_fn
from polish_config import POLISH, FULL, FIRST, AVERAGES

SUBSETS = {"dev-clean": (2703, 54402), "dev-other": (2864, 50948)}
SAMPLE_PAIRS = [(c,r) for r in (0,1,2) for c in (5,11,16)]
FULL_PAIRS = [(c,r) for r in (0,1,2) for c in (5,6,7,9,11,16)]
EPOCHS = FULL if POLISH else (8,16,21,24)
OFFSET = FIRST if POLISH else 0
LAST = EPOCHS[-1]


@torch.inference_mode()
def evaluate_dev(sv, epoch, full, rank, label=None, weights_digest=None):
    assert OFFSET < epoch <= LAST and (not full or epoch in EPOCHS)
    pairs = FULL_PAIRS if full else SAMPLE_PAIRS
    label = label or (f"e{epoch}_full" if full else f"e{epoch}_sample")
    frontend = L.StreamingFrontend(str(MODEL/"am.mvn"), dither=0.)
    assert frontend.backend == "funasr_wavfrontend"
    tok = L.SpTokenizer(str(MODEL/"chn_jpn_yue_eng_ko_spectok.bpe.model"), str(MODEL/"tokens.json"))
    modes = [LocalZero(sv), Lookahead(sv,1), Lookahead(sv,2)]
    items = {k: [] for k in SUBSETS}
    for line in (PROJECT/"data/manifest_dev.jsonl").open():
        u = json.loads(line)
        items[u["subset"]].append(dict(utt_id=u["utterance_id"], subset=u["subset"], audio=u["audio_path"],
                                      transcript=u["transcript"], num_samples=u["num_samples"], words=[]))
    old_training = sv.model.training
    sv.eval()
    totals = {}
    id_hash = {}
    with (result_dir()/f"{label}_rank{rank}.jsonl").open("w") as records:
        for subset,(n,words) in SUBSETS.items():
            assert len(items[subset]) == n
            chosen = items[subset] if full else random.Random(SEED).sample(items[subset],400)
            ds = L.LibriSpeechStreamDataset(chosen,tok,frontend,[5],seed=SEED,fixed_tier=5)
            assert len(ds)==len(chosen)
            identifiers = [it["utt_id"] for it in chosen]
            assert len(set(identifiers))==len(chosen)
            id_hash[subset] = hashlib.sha256("\n".join(identifiers).encode()).hexdigest()
            order = list(L.BucketBatchSampler([it["t_est"] for it in ds.items],8,SEED,0))
            assert sorted(i for b in order for i in b)==list(range(len(ds)))
            loader = DataLoader(ds,batch_sampler=order[rank::8],num_workers=2,collate_fn=L.collate_stream,
                                pin_memory=True,worker_init_fn=worker_init_fn,
                                generator=torch.Generator().manual_seed(SEED+rank))
            counts = Counter()
            for batch in loader:
                feats = batch["feats"].cuda(non_blocking=True)
                lengths = batch["feat_lens"].tolist()
                lens = batch["feat_lens"].cuda(non_blocking=True)
                refs = [L.normalize_hyp(L.norm_text(s)) for s in batch["transcripts"]]
                per_utt = [dict(uid=uid,subset=subset,words=len(ref),errors={})
                           for uid,ref in zip(batch["utt_ids"],refs)]
                for c,r in pairs:
                    blocks = torch.nn.utils.rnn.pad_sequence([torch.tensor(L.block_lengths(n,c))
                                                               for n in lengths],batch_first=True).cuda()
                    out = modes[r].forward_reference(feats,lens,blocks,torch.full_like(lens,c))
                    ids = out.ctc_logits.argmax(-1).cpu().tolist()
                    del out
                    key = f"{subset}_c{c}_r{r}"
                    for i,ref in enumerate(refs):
                        hyp = L.normalize_hyp(tok.decode(L.greedy_decode(ids[i][:lengths[i]])))
                        errors,w = L.words_wer(ref,hyp)
                        counts[key,"errors"] += errors
                        counts[key,"words"] += w
                        counts[key,"utts"] += 1
                        per_utt[i]["errors"][f"c{c}_r{r}"] = errors
                for row in per_utt:
                    records.write(json.dumps(row)+"\n")
            for c,r in pairs:
                key = f"{subset}_c{c}_r{r}"
                t = torch.tensor([counts[key,m] for m in ("errors","words","utts")],device=rank)
                dist.all_reduce(t)
                e,w,k = t.tolist()
                assert k==len(ds) and (not full or w==words) and w>0
                totals[key] = dict(errors=e,words=w,utts=k,wer=100*e/w)
    if rank==0:
        write_json(label,dict(epoch=epoch,step=(epoch-OFFSET)*UPDATES,cells=totals,ids_sha256=id_hash,
                              frontend=frontend.backend,precision="fp32",greedy=True,weights_digest=weights_digest))
        if not full:
            sample_curve(epoch)
    dist.barrier()
    sv.train(old_training)


def sample_curve(epoch):
    from statistics import mean
    values = []
    for e in range(OFFSET+1,epoch+1):
        cells = json.loads((result_dir()/f'e{e}_sample.json').read_text())['cells']
        assert len(cells)==18
        values.append([mean(cells[f'{s}_c{c}_r{r}']['wer'] for s in SUBSETS for c in (5,11,16))
                       for r in range(3)])
    write_json('sample_curve',dict(epochs=list(range(OFFSET+1,epoch+1)),mean_six=values))


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    assert dist.get_world_size()==8
    label = os.environ['V3_DEV_MODEL']
    assert label in {f'e{e}' for e in EPOCHS} | (set(AVERAGES) if POLISH else {'avg_cooldown','avg_top3'})
    epoch = int(label[1:]) if label.startswith('e') else LAST
    ck = torch.load(result_dir()/f'{label}.pt',mmap=True,map_location="cpu",weights_only=False)
    if label.startswith('e'):
        assert ck['global_step']==(epoch-OFFSET)*UPDATES
    sv = load_offline()
    sv.model.load_state_dict(ck["model"],strict=True)
    from v3_model import model_hash
    actual = model_hash(sv.model)
    assert actual==ck["model_digest"]
    del ck
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    evaluate_dev(sv.to(rank),epoch,True,rank,label+"_full",actual)
    dist.destroy_process_group()


if __name__=="__main__":
    main()