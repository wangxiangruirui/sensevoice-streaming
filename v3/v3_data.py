"""Train-only waveform augmentation, deterministic per utterance and epoch."""
import itertools
import json
import os
import random
import time

from polish_config import POLISH

import soundfile as sf
import torch
from funasr.frontends.wav_frontend import WavFrontend, apply_lfr
from torchaudio.transforms import Resample

from v3_model import L, MODEL, PROJECT, SEED, UPDATES


def worker_init_fn(worker_id):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    assert torch.get_num_threads() == 1


def read_wave(item):
    wav, sr = sf.read(item["audio"], dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    assert sr == 16000 and len(wav) == item["num_samples"], item["utt_id"]
    return torch.from_numpy(wav)


def features():
    return WavFrontend(cmvn_file=str(MODEL / "am.mvn"), fs=16000, window="hamming",
                       n_mels=80, frame_length=25, frame_shift=10, lfr_m=7, lfr_n=6,
                       dither=0., snip_edges=True).eval()


def spec_mask(mat, shift, rng):
    frames, bins = mat.shape
    mask = torch.zeros_like(mat, dtype=torch.bool)
    for _ in range(2):
        width = rng.randint(0, 15)
        start = rng.randint(0, bins-width)
        mask[:, start:start+width] = True
    for _ in range(2):
        width = rng.randint(0, min(50, frames//20))
        start = rng.randint(0, frames-width)
        mask[start:start+width] = True
    return torch.where(mask, -shift[:bins], mat), mask


class Augmented(L.LibriSpeechStreamDataset):
    def __init__(self, items, epoch=0):
        tok = L.SpTokenizer(str(MODEL/"chn_jpn_yue_eng_ko_spectok.bpe.model"), str(MODEL/"tokens.json"))
        super().__init__(items, tok, features(), range(5, 17), seed=SEED, epoch=epoch)
        assert len(self) == len(items) and not tok.n_oov
        self.resamplers = {}
        self.assigned_tiers = {}
        self.augment = not POLISH

    def rng(self, item, operation):
        return random.Random(f"{self.seed}:{self.epoch}:{item['utt_id']}:{operation}")

    def speed(self, item):
        return self.rng(item, "speed").choice((9, 10, 11))

    @staticmethod
    def minimum(item):
        ids = item["targets"]
        return len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))

    def est_length(self, item):
        speed = self.speed(item)
        samples = (item["num_samples"] * 10 + speed - 1) // speed
        length = L.est_feat_frames(samples)
        return length if length >= self.minimum(item) else item["t_est"]

    def perturb(self, wav, speed, min_frames):
        if speed == 10:
            return wav, speed
        if speed not in self.resamplers:
            self.resamplers[speed] = Resample(speed * 1600, 16000)
        out = self.resamplers[speed](wav)
        if speed == 11 and L.est_feat_frames(len(out)) < min_frames:
            return wav, 10
        return out, speed

    def __getitem__(self, idx):
        item = self.items[idx]
        t0 = time.perf_counter()
        wav = read_wave(item)
        t1 = time.perf_counter()
        requested = self.speed(item) if self.augment else 10
        wav, actual = self.perturb(wav, requested, self.minimum(item))
        t2 = time.perf_counter()
        mat, lengths = self.frontend.forward_fbank(wav[None], torch.tensor([len(wav)]))
        t3 = time.perf_counter()
        covered = 0
        if self.augment:
            masked, mask = spec_mask(mat[0], self.frontend.cmvn[0], self.rng(item, "mask"))
            mat = masked[None]
            covered = int(mask.sum())
        feats, flen = self.frontend.forward_lfr_cmvn(mat, lengths)
        t4 = time.perf_counter()
        n = int(flen[0])
        ids = item["targets"]
        assert n == L.est_feat_frames(len(wav)) and n >= self.minimum(item) and min(ids) > 0, item["utt_id"]
        tier = self.assigned_tiers[idx] if idx in self.assigned_tiers else self.tier_for(idx)
        return dict(utt_id=item["utt_id"], subset=item["subset"], feats=feats[0], feat_len=n,
                    blocks=torch.tensor(L.block_lengths(n,tier)), tier=tier,
                    transcript=item["transcript"], words=[], targets=torch.tensor(ids),
                    stats=dict(requested=requested, actual=actual, covered=covered, bins=mat.numel(),
                               timings=[t1-t0,t2-t1,t3-t2,t4-t3], threads=torch.get_num_threads()))


def collate(batch):
    start = time.perf_counter()
    out = L.collate_stream(batch)
    out["stats"] = [row["stats"] for row in batch]
    out["collate_s"] = time.perf_counter() - start
    return out


def dataset(rank, limit=None):
    items = []
    with (PROJECT/"data/manifest_train.jsonl").open() as stream:
        for line in itertools.islice(itertools.islice(stream, rank, None, 8), limit):
            row = json.loads(line)
            assert row["subset"] in ("train-clean-100", "train-clean-360", "train-other-500")
            items.append(dict(utt_id=row["utterance_id"], subset=row["subset"], audio=row["audio_path"],
                              transcript=row["transcript"], num_samples=row["num_samples"], words=[]))
    return Augmented(items)


def batches(ds, rank):
    lengths = [ds.est_length(row) if ds.augment else row["t_est"] for row in ds.items]
    # Draw a stratified uniform assignment per utterance. Full strata have multiples
    # of eight, so bucketing never needs a mixed-C tail or repeated utterances.
    rng = random.Random(f"{SEED}:{ds.epoch}:{rank}:strata")
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    tiers = list(range(5,17))
    rng.shuffle(tiers)
    result = []
    for j, tier in enumerate(tiers):
        count = 2*UPDATES//12 + int(j < 2*UPDATES%12)
        members = indices[-8*count:]
        del indices[-8*count:]
        ds.assigned_tiers.update(dict.fromkeys(members, tier))
        ordered = sorted(members, key=lambda i: lengths[i]*(1+0.15*rng.random()))
        result.extend(ordered[i:i+8] for i in range(0,len(ordered),8))
    rng.shuffle(result)
    assert len(result) == 2*UPDATES and len(indices) < 8
    return result

def schedule(epoch):
    """Use absolute microbatch positions so 300-batch groups span epoch boundaries."""
    start = epoch * (2*UPDATES)
    stop = start + 2*UPDATES
    seq = []
    for group in range(start//300, (stop-1)//300+1):
        rights = [0,1,2]*100
        random.Random(f"{SEED}:right:{group}").shuffle(rights)
        offset = group*300
        seq.extend(rights[max(0,start-offset):min(300,stop-offset)])
    assert len(seq)==2*UPDATES
    return seq
