"""配置 v3.1 精修后四轮参考转写蒸馏。"""
import json
import os
import re
import time
from pathlib import Path

OUT = Path(__file__).resolve().parent
V3 = OUT.parents[1] / 'v3'
ORIGINAL = V3.parent / 'runs/streaming'
E32 = ORIGINAL / 'e32.pt'
SOURCE = json.loads((OUT/'control/source.json').read_text())
assert SOURCE['epoch'] == 32 and Path(SOURCE['checkpoint']).parts[-3:] == E32.parts[-3:]
E32_SHA = SOURCE['sha256']
assert re.fullmatch(r'[0-9a-f]{64}', E32_SHA)
FIRST, EPOCHS, UPDATES = 32, 4, 2197
INITIAL_STEPS = TOTAL = EPOCHS * UPDATES


def save_json(name, data):
    path = OUT/name
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def progress(phase, **details):
    if int(os.environ['LOCAL_RANK']) == 0:
        save_json('progress.json', dict(phase=phase, timestamp=time.time(), **details))
