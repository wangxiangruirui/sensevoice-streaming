import glob

import soundfile as sf

root = "/hpc_stor03/sjtu_home/xiangrui.wang/datasets/librispeech/LibriSpeech"
patterns = [
    root + "/dev-clean/2277/*/*.flac",
    root + "/test-clean/1089/*/*.flac",
    root + "/dev-clean/1462/*/*.flac",
]
for pat in patterns:
    files = sorted(glob.glob(pat))
    print(pat.split("LibriSpeech/")[1], len(files))
    for f in files[:8]:
        print("  ", f.split("/")[-1], round(sf.info(f).duration, 2))
    # longest
    if files:
        ds = [(round(sf.info(f).duration, 2), f) for f in files]
        ds.sort(reverse=True)
        print("  longest:", ds[0][0], ds[0][1].split("/")[-1])
