"""Frontend determinism / fidelity probe (Agent C).

Checks, in the image that actually runs training:
  1. which fbank backend StreamingFrontend resolved (must record one);
  2. two independently constructed funasr WavFrontend instances produce the
     same features for the same waveform (catches hidden dither/randomness);
  3. our StreamingFrontend agrees with funasr's own frontend to float tolerance
     (training features must match the features the pretrained model and the
     evaluation pipeline see);
  4. dither is explicitly 0.0 (shared/COMMON_RULES.md #1): two consecutive
     extractions of the same waveform are bit-identical.
"""
import os
import sys
import numpy as np
import torch

MD = "/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/models/SenseVoiceSmall"
WAV = ("/hpc_stor03/sjtu_home/xiangrui.wang/datasets/librispeech/LibriSpeech/"
       "dev-clean/1272/128104/1272-128104-0000.flac")
import soundfile as sf
wav, sr = sf.read(WAV, dtype="float32")
print("wav", wav.shape, sr, "dtype", wav.dtype)

from funasr.frontends.wav_frontend import WavFrontend
kwargs = dict(cmvn_file=os.path.join(MD, "am.mvn"), fs=16000, window="hamming",
              n_mels=80, frame_length=25, frame_shift=10, lfr_m=7, lfr_n=6,
              dither=0.0)
t = torch.from_numpy(wav)[None]
ln = torch.tensor([int(wav.shape[0])])
fe_a = WavFrontend(**kwargs).eval()
fe_b = WavFrontend(**kwargs).eval()
with torch.no_grad():
    a, _ = fe_a(t, ln)
    b, _ = fe_b(t, ln)
a = a[0].numpy()
b = b[0].numpy()
print("funasr instance A vs B: maxdiff", float(np.abs(a - b).max()),
      "shape", a.shape)

sys.path.insert(0, "/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/train")
import sv_stream_lib as L
ours = L.StreamingFrontend(os.path.join(MD, "am.mvn"), dither=0.0)
print("resolved backend:", ours.backend, "| has funasr module:", ours._funasr is not None)
c1 = ours.extract(wav)
c2 = ours.extract(wav)
print("our extract shape", c1.shape, "deterministic:", bool(np.array_equal(c1, c2)),
      "maxdiff run1-vs-run2", float(np.abs(c1 - c2).max()))
n = min(a.shape[0], c1.shape[0])
print("funasr vs ours: maxdiff", float(np.abs(a[:n] - c1[:n]).max()),
      "meandiff", float(np.abs(a[:n] - c1[:n]).mean()))
print("PROBE_OK")
