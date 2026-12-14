"""Copy a trusted, completed epoch into a fresh run directory before allocation."""
from pathlib import Path
import argparse
import json
import math
import shutil
import zipfile

from follow import fingerprint, load, resume_weights
from policy import FIRST, LIMIT, decide


def prepare(src, out, epoch, updates=2197):
    if out.exists() or not FIRST < epoch < LIMIT:
        raise ValueError('expected a new output directory and a completed non-final epoch')
    if (src/'training_done.json').exists() or not load(src/'smoke.json')['passed']:
        raise ValueError('expected an interrupted training run with passing smoke tests')
    plan = decide(src, epoch)
    weights = plan['schedule'][epoch]
    upcoming = resume_weights(src, epoch, (weights['alpha'], weights['beta']))
    config = load(src/'config.json')
    steps = (epoch-FIRST)*updates
    baseline = load(src/f'dev_e{FIRST}.json')['sha256']
    if baseline != config['initial_sha256'] or baseline != load(src/'baseline_archive/recipe.json')['sha256']:
        raise ValueError('baseline mismatch')
    hashes = {'baseline_archive/best_streaming_ctc.pt': baseline}
    names = ['baseline_archive/recipe.json', 'calibration.json', 'config.json', 'smoke.json',
             'schedule.json', 'latest.pt', f'dev_e{FIRST}.json']
    for e in range(FIRST+1, epoch+1):
        names.extend([f'dev_e{e}.json', f'decision_e{e}.json'])
        hashes[f'e{e}.pt'] = load(src/f'dev_e{e}.json')['sha256']
    names.extend(hashes)
    for key in load(src/f'dev_e{FIRST}.json')['cells']:
        names.append(f'baseline_{key}.npy')
    for rank in range(8):
        name = f'rank{rank}.jsonl'
        count = 0
        with (src/name).open() as stream:
            for count, line in enumerate(stream, 1):
                row = json.loads(line)
                e = FIRST + 1 + (count-1)//updates
                if (count > steps or row['step'] != count or row['epoch'] != e
                        or not math.isfinite(row['loss'])
                        or any(row[k] != v for k, v in plan['schedule'][e].items())):
                    raise ValueError(f'inconsistent {name} at step {count}')
        if count != steps:
            raise ValueError(f'incomplete {name}')
        names.append(name)
    with zipfile.ZipFile(src/'latest.pt') as archive:
        if archive.testzip() is not None:
            raise ValueError('invalid restart checkpoint')
    out.mkdir(parents=True, exist_ok=False)
    (out/'control').mkdir()
    (out/'baseline_archive').mkdir()
    manifest = []
    for name in names:
        path = src/name
        if not path.stat().st_size:
            raise ValueError(f'empty {name}')
        expected = hashes[name] if name in hashes else fingerprint(path)
        shutil.copyfile(path, out/name)
        if fingerprint(out/name) != expected:
            raise ValueError(f'wrong fingerprint for {name}')
        manifest.append(f'{expected}  {name}')
    receipt = dict(epoch=epoch, step=steps, baseline=baseline, next_weights=upcoming,
                   source=str(src.resolve()), sha256=hashes[f'e{epoch}.pt'])
    (out/'control/resume.json').write_text(json.dumps(receipt, indent=2))
    manifest.append(f"{fingerprint(out/'control/resume.json')}  control/resume.json")
    (out/'control/resume.sha256').write_text(chr(10).join(manifest)+chr(10))
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('previous', type=Path)
    parser.add_argument('epoch', type=int)
    args = parser.parse_args()
    destination = Path(__file__).resolve().parents[2]/'runs/distillation'
    print(prepare(args.previous, destination, args.epoch))
