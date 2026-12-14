"""从上次选出的流式模型继续联合蒸馏。"""
import json
import os
import re
import time
from pathlib import Path
from policy import FIRST, PLANNED

OUT = Path(__file__).resolve().parent
V3 = OUT.parents[1] / 'v3'
ORIGINAL = V3.parent / 'runs/incumbent'
BASELINE = ORIGINAL / 'best_streaming_ctc.pt'
SOURCE = json.loads((OUT/'control/source.json').read_text())
assert SOURCE['epoch'] == FIRST and Path(SOURCE['checkpoint']).parts[-3:] == BASELINE.parts[-3:]
BASELINE_SHA = SOURCE['sha256']
assert re.fullmatch(r'[0-9a-f]{64}', BASELINE_SHA)
UPDATES = 2197
INITIAL_STEPS = PLANNED * UPDATES


def save_json(name, data):
    path = OUT/name
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def progress(phase, **details):
    if int(os.environ['LOCAL_RANK']) == 0:
        save_json('progress.json', dict(phase=phase, timestamp=time.time(), **details))
