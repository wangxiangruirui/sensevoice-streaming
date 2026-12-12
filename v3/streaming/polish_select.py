"""Choose from four polish epochs, three averages and the frozen E24 baseline."""
import json
import shutil
import sys

import torch
from polish_config import (BASE_SELECTION, BASE, OUT, E24, E24_SHA, FULL, AVERAGES, POLISH,
                           average_groups, mean18, winner)
from v3_model import L, digest, load_offline, model_hash, result_dir, write_json


def evaluation(label):
    folder = BASE if label == 'e24' else OUT
    candidate = BASE_SELECTION['winner'] if label == 'e24' else label
    return json.loads((folder / f'{candidate}_full.json').read_text())


def weights(label):
    if label == 'e24':
        assert digest(E24) == E24_SHA
        return torch.load(E24, mmap=True, map_location='cpu', weights_only=True)
    return torch.load(OUT/f'{label}.pt', mmap=True, map_location='cpu', weights_only=True)['model']


def main():
    assert POLISH and result_dir() == OUT
    singles = ['e24', *(f'e{e}' for e in FULL)]
    scores = {k: mean18(evaluation(k)['cells']) for k in singles}
    assert scores['e24'] == BASE_SELECTION['mean18'][BASE_SELECTION['winner']]
    groups = average_groups(scores)
    sv = load_offline()
    if sys.argv[1] == 'average':
        for label, epochs in groups.items():
            states = [weights(f'e{e}') for e in epochs]
            assert all(state.keys() == states[0].keys() for state in states)
            avg = {}
            for k in states[0]:
                tensors = [state[k] for state in states]
                assert all(t.dtype == torch.float32 for t in tensors)
                avg[k] = torch.stack(tensors).mean(0)
            sv.model.load_state_dict(avg, strict=True)
            L.save_checkpoint(str(OUT/f'{label}.pt'), dict(model=avg, model_digest=model_hash(sv.model),
                                                         epochs=epochs))
        return
    assert sys.argv[1] == 'export'
    scores.update({k: mean18(evaluation(k)['cells']) for k in AVERAGES})
    best = winner(scores)
    dest = OUT/'best_streaming_ctc.pt'
    if best == 'e24':
        assert digest(E24) == E24_SHA
        tmp = dest.with_suffix('.tmp')
        shutil.copyfile(E24, tmp)
        tmp.replace(dest)
    else:
        L.save_checkpoint(str(dest), weights(best))
    exported = torch.load(dest, mmap=True, map_location='cpu', weights_only=True)
    assert len(exported) == 916 and sum(t.numel() for t in exported.values()) == 233990207
    assert all(t.dtype == torch.float32 for t in exported.values())
    sv.model.load_state_dict(exported, strict=True)
    assert model_hash(sv.model) == evaluation(best)['weights_digest']
    write_json('selection', dict(winner=best, mean18=scores, sha256=digest(dest), source_sha256=E24_SHA,
                                 averages=groups, stage1_winner=BASE_SELECTION['winner']))
    lines = ['# 精修 Dev 选模', '', f'选中 {best}，十八格均值 {scores[best]:.4f}%。', '',
             '| 候选 | 十八格 WER % | 平均轮次 |', '|---|---:|---|']
    lines.extend(f'| {k} | {v:.4f} | {groups.get(k, "")} |' for k, v in scores.items())
    (OUT/'DEV_SUMMARY.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
