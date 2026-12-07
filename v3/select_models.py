"""Rank only frozen dev results. Average all weights on CPU in FP32."""
import json
import sys
from statistics import mean

import torch
from v3_model import L, result_dir, load_offline, write_json, digest, model_hash, MODEL_SHA
from dev import EPOCHS, SUBSETS


def score(label):
    data=json.loads((result_dir()/f'{label}_full.json').read_text())
    cells=data['cells']
    assert len(cells)==36
    for key,cell in cells.items():
        subset=key.split('_')[0]
        assert (cell['utts'],cell['words'])==SUBSETS[subset]
    return mean(cells[f'{s}_c{c}_r{r}']['wer'] for s in SUBSETS for c in (5,11,16) for r in range(3))


def checkpoint(label):
    return torch.load(result_dir()/f'{label}.pt',mmap=True,map_location='cpu',weights_only=False)


def average(label,epochs):
    assert len(set(epochs))==3
    weights=[checkpoint(f'e{e}')['model'] for e in epochs]
    assert all(state.keys()==weights[0].keys() for state in weights)
    avg={}
    for k in weights[0]:
        xs=[state[k] for state in weights]
        assert all(v.dtype==torch.float32 for v in xs)
        avg[k]=torch.stack(xs).mean(0)
    sv=load_offline()
    sv.model.load_state_dict(avg,strict=True)
    L.save_checkpoint(str(result_dir()/f'{label}.pt'),dict(model=avg,model_digest=model_hash(sv.model),epochs=epochs))


def main():
    out=result_dir()
    singles=[f'e{e}' for e in EPOCHS]
    if sys.argv[1]=='average':
        best=sorted(EPOCHS,key=lambda e:(score(f'e{e}'),e))[:3]
        average('avg_top3',best)
        average('avg_cooldown',[22,23,24])
        return
    scores={k:score(k) for k in singles+['avg_cooldown','avg_top3']}
    winner=min(scores,key=scores.get)
    ck=checkpoint(winner)
    sv=load_offline()
    sv.model.load_state_dict(ck['model'],strict=True)
    expected=model_hash(sv.model)
    assert expected==ck['model_digest']==json.loads((out/f'{winner}_full.json').read_text())['weights_digest']
    dest=out/'best_streaming_ctc.pt'
    L.save_checkpoint(str(dest),sv.model.state_dict())
    exported=torch.load(dest,map_location='cpu',mmap=True,weights_only=True)
    assert len(exported)==916 and sum(v.numel() for v in exported.values())==233990207
    sv.model.load_state_dict(exported,strict=True)
    assert model_hash(sv.model)==expected
    payload=dict(winner=winner,mean18=scores,sha256=digest(dest),source_sha256=MODEL_SHA,
                 averages={k:checkpoint(k)['epochs'] for k in ('avg_top3','avg_cooldown')})
    write_json('selection',payload)
    lines=['# 24 轮 dev 选模','',f'最终导出 {winner}，18 格等权平均 WER {scores[winner]:.4f}%。',
           f"导出权重 SHA-256 为 `{payload['sha256']}`。",'',
           f"两项平均模型使用的轮次为 {payload['averages']}。",'',
           '| 候选 | 完整 dev 十八格 WER % |','|---|---:|']
    lines.extend(f'| {k} | {v:.4f} |' for k,v in scores.items())
    (out/'DEV_SUMMARY.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
